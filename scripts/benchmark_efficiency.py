#!/usr/bin/env python3
"""Experiment B: deployment efficiency of SwinIR and fixed NOUS.

The NOUS checkpoint is loaded before pruning. Inactive NAS candidates and
architecture parameters are then removed, so Params/FLOPs/latency describe
the fixed deployment network instead of the search supernet.
"""

import argparse
import csv
import gc
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


MSA_OPS = ["wmsa", "dwconv3", "dwconv5", "dwconv3_dil2", "avgpool", "zero"]
MLP_OPS = ["mlp", "geglu", "swiglu", "convffn_dw3", "convffn_dil2", "zero"]
FIXED_MSA = [2] * 6  # DWConv5 in all six blocks of RSTB 6
FIXED_MLP = [1] * 6  # GEGLU in all six blocks of RSTB 6


class FixedController(nn.Module):
    """Parameter-free controller used after pruning to one operator."""

    def hard_idx(self, which):
        if which not in ("msa", "mlp"):
            raise ValueError(which)
        return 0


def parse_args():
    here = Path(__file__).resolve().parent
    default_repo = here.parent
    parser = argparse.ArgumentParser(
        description="Profile fixed NOUS and its SwinIR backbone on one input."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional final NOUS *_G.pth checkpoint. Efficiency is architecture-only.",
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp16"))
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument(
        "--models",
        default="swinir,nous",
        help="Comma-separated subset of: swinir,nous",
    )
    parser.add_argument("--output-dir", type=Path, default=here.parent / "results" / "efficiency")
    parser.add_argument(
        "--allow-nonstrict",
        action="store_true",
        help="Allow missing/unexpected checkpoint keys. Strict loading is safer.",
    )
    return parser.parse_args()


def import_model_code(repo_root):
    repo_root = repo_root.resolve()
    network_file = repo_root / "models" / "network_swinir.py"
    if not network_file.is_file():
        raise FileNotFoundError("Cannot find {}".format(network_file))
    sys.path.insert(0, str(repo_root))
    from models.network_swinir import NASAttentionMix, NASMLPMix, SwinIR

    return SwinIR, NASAttentionMix, NASMLPMix


def common_model_args():
    return dict(
        upscale=4,
        in_chans=3,
        img_size=128,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )


def build_model(kind, swinir_cls):
    kwargs = common_model_args()
    if kind == "swinir":
        kwargs["enable_nas"] = False
    elif kind == "nous":
        kwargs.update(
            enable_nas=True,
            nas_target_layers=[5],
            nas_share_alpha=False,
            nas_msa_ops=MSA_OPS,
            nas_mlp_ops=MLP_OPS,
            nas_tau_start=5.0,
            nas_tau_end=0.1,
            nas_tau_warmup=10000,
            nas_tau_decay_iters=200000,
            nas_topk_msa=2,
            nas_topk_mlp=2,
            nas_topk_tau_threshold=1.0,
            nas_hard=True,
            nas_hard_from_alpha=False,
            nas_fixed_msa_idx=FIXED_MSA,
            nas_fixed_mlp_idx=FIXED_MLP,
            nas_freeze_alpha_when_hard=True,
        )
    else:
        raise ValueError("Unknown model: {}".format(kind))
    return swinir_cls(**kwargs)


def unwrap_state_dict(obj):
    if not isinstance(obj, dict):
        raise TypeError("Checkpoint must contain a state_dict-like dictionary.")
    for key in ("params_ema", "params", "state_dict", "model"):
        value = obj.get(key)
        if isinstance(value, dict):
            obj = value
            break
    clean = {}
    for key, value in obj.items():
        new_key = key[7:] if key.startswith("module.") else key
        clean[new_key] = value
    return clean


def load_checkpoint(model, checkpoint, strict=True):
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint))
    raw = torch.load(str(checkpoint), map_location="cpu")
    state = unwrap_state_dict(raw)
    incompatible = model.load_state_dict(state, strict=strict)
    return {
        "path": str(checkpoint),
        "strict": strict,
        "missing_keys": list(getattr(incompatible, "missing_keys", [])),
        "unexpected_keys": list(getattr(incompatible, "unexpected_keys", [])),
    }


def prune_fixed_nas(model, attention_mix_cls, mlp_mix_cls):
    """Keep only the hard-selected operator in every searched block."""
    selected = []
    for name, module in list(model.named_modules()):
        if isinstance(module, attention_mix_cls):
            index = module.controller.hard_idx("msa")
            if index is None:
                raise RuntimeError("{} has no hard MSA choice".format(name))
            op_name = module.op_names[index]
            module.ops = nn.ModuleList([module.ops[index]])
            module.op_names = [op_name]
            module.controller = FixedController()
            selected.append({"scope": name, "branch": "msa", "operator": op_name})
        elif isinstance(module, mlp_mix_cls):
            index = module.controller.hard_idx("mlp")
            if index is None:
                raise RuntimeError("{} has no hard MLP choice".format(name))
            op_name = module.op_names[index]
            module.ops = nn.ModuleList([module.ops[index]])
            module.op_names = [op_name]
            module.controller = FixedController()
            selected.append({"scope": name, "branch": "mlp", "operator": op_name})

    if len(selected) != 12:
        raise RuntimeError("Expected 12 fixed branches, found {}".format(len(selected)))
    model.nas_controllers = nn.ModuleList()
    return selected


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def percentile(values, q):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(q * len(ordered))) - 1))
    return ordered[index]


def profile_flops(model, sample, device_type):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device_type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    if device_type == "cuda":
        torch.cuda.synchronize()
    with torch.inference_mode():
        with torch.profiler.profile(activities=activities, with_flops=True) as profiler:
            output = model(sample)
    if device_type == "cuda":
        torch.cuda.synchronize()
    flops = sum(int(event.flops or 0) for event in profiler.key_averages())
    if flops <= 0:
        raise RuntimeError("torch.profiler returned zero FLOPs")
    return flops, list(output.shape)


def time_inference(model, sample, warmup, repeat, device_type):
    with torch.inference_mode():
        for _ in range(warmup):
            output = model(sample)
        if device_type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
            for index in range(repeat):
                starts[index].record()
                output = model(sample)
                ends[index].record()
            torch.cuda.synchronize()
            times = [start.elapsed_time(end) for start, end in zip(starts, ends)]
            peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        else:
            times = []
            peak_mib = None
            for _ in range(repeat):
                begin = time.perf_counter()
                output = model(sample)
                times.append((time.perf_counter() - begin) * 1000.0)
    return {
        "latency_mean_ms": statistics.mean(times),
        "latency_median_ms": statistics.median(times),
        "latency_std_ms": statistics.pstdev(times),
        "latency_p95_ms": percentile(times, 0.95),
        "peak_memory_mib": peak_mib,
        "output_shape": list(output.shape),
    }


def benchmark_one(kind, args, classes, device):
    swinir_cls, attention_mix_cls, mlp_mix_cls = classes
    model = build_model(kind, swinir_cls)
    checkpoint_info = None
    selected_ops = []

    if kind == "nous" and args.checkpoint is not None:
        checkpoint_info = load_checkpoint(
            model, args.checkpoint, strict=not args.allow_nonstrict
        )
    if kind == "nous":
        selected_ops = prune_fixed_nas(model, attention_mix_cls, mlp_mix_cls)

    model.eval().to(device)
    if args.precision == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 timing is only supported with --device cuda")
        model.half()
        dtype = torch.float16
    else:
        dtype = torch.float32

    sample = torch.randn(
        1, 3, args.input_size, args.input_size, device=device, dtype=dtype
    )
    total_params, trainable_params = count_parameters(model)
    timing = time_inference(model, sample, args.warmup, args.repeat, device.type)
    flops, profiler_output_shape = profile_flops(model, sample, device.type)
    if profiler_output_shape != timing["output_shape"]:
        raise RuntimeError("Output shape changed between timing and FLOP profiling")

    result = {
        "model": "NOUS-fixed" if kind == "nous" else "SwinIR",
        "params": total_params,
        "params_m": total_params / 1e6,
        "trainable_params": trainable_params,
        "flops": flops,
        "flops_g": flops / 1e9,
        "input_shape": list(sample.shape),
        "precision": args.precision,
        "checkpoint": checkpoint_info,
        "selected_ops": selected_ops,
    }
    result.update(timing)

    del sample, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def hardware_info(device):
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=props.name,
            gpu_total_memory_gib=props.total_memory / (1024.0 ** 3),
        )
    return info


def save_results(payload, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiment_b_results.json"
    csv_path = output_dir / "experiment_b_results.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    fields = [
        "model",
        "params_m",
        "flops_g",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_std_ms",
        "latency_p95_ms",
        "peak_memory_mib",
        "precision",
        "input_shape",
        "output_shape",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in payload["results"]:
            writer.writerow({key: result.get(key) for key in fields})
    return json_path, csv_path


def main():
    args = parse_args()
    if args.input_size <= 0 or args.input_size % 8 != 0:
        raise ValueError("--input-size must be a positive multiple of window size 8")
    if args.warmup < 1 or args.repeat < 2:
        raise ValueError("Use at least 1 warmup and 2 timed repetitions")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this experiment on the paper GPU.")

    requested = [item.strip().lower() for item in args.models.split(",") if item.strip()]
    if not requested or any(item not in ("swinir", "nous") for item in requested):
        raise ValueError("--models must contain only swinir and/or nous")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    classes = import_model_code(args.repo_root)
    results = []
    for kind in requested:
        print("\nProfiling {} ...".format(kind))
        result = benchmark_one(kind, args, classes, device)
        results.append(result)
        print(
            "{model}: Params={params_m:.3f} M, FLOPs={flops_g:.3f} G, "
            "Time={latency_mean_ms:.3f} ms, Peak={peak_memory_mib}".format(**result)
        )

    payload = {
        "measurement": {
            "flops_definition": "torch.profiler executed FLOPs (one forward pass)",
            "latency_definition": "batch=1; mean over timed repetitions",
            "warmup": args.warmup,
            "repeat": args.repeat,
            "repo_root": str(args.repo_root.resolve()),
        },
        "hardware": hardware_info(device),
        "results": results,
    }
    json_path, csv_path = save_results(payload, args.output_dir)
    print("\nSaved:\n  {}\n  {}".format(json_path, csv_path))


if __name__ == "__main__":
    main()
