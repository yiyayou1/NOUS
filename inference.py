#!/usr/bin/env python3
"""Run x4 super-resolution with the fixed NOUS model."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models import build_nous_x4


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="NOUS x4 inference")
    parser.add_argument("--input", type=Path, required=True, help="Input image or directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/nous_x4.pth"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--tile", type=int, default=0, help="Tile size; 0 processes the full image")
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--fp16", action="store_true", help="Use FP16 on CUDA")
    return parser.parse_args()


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def unwrap_state_dict(payload):
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint must contain a state dictionary")
    for key in ("params_ema", "params", "state_dict", "model"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            payload = nested
            break
    return {key.removeprefix("module."): value for key, value in payload.items()}


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. See checkpoints/README.md for the expected file."
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return unwrap_state_dict(payload)


def pad_to_window(tensor, window_size=8):
    height, width = tensor.shape[-2:]
    pad_h = (window_size - height % window_size) % window_size
    pad_w = (window_size - width % window_size) % window_size
    if pad_h:
        tensor = torch.cat((tensor, torch.flip(tensor, (2,))), dim=2)[:, :, : height + pad_h, :]
    if pad_w:
        tensor = torch.cat((tensor, torch.flip(tensor, (3,))), dim=3)[:, :, :, : width + pad_w]
    return tensor, height, width


def tiled_forward(model, tensor, scale, tile, overlap):
    if tile <= 0:
        return model(tensor)
    if tile % 8:
        raise ValueError("--tile must be a multiple of the window size (8)")
    if overlap < 0 or overlap >= tile:
        raise ValueError("--overlap must satisfy 0 <= overlap < tile")

    batch, channels, height, width = tensor.shape
    tile = min(tile, height, width)
    if tile % 8:
        tile -= tile % 8
    stride = tile - overlap
    h_starts = list(range(0, max(height - tile, 0), stride)) + [height - tile]
    w_starts = list(range(0, max(width - tile, 0), stride)) + [width - tile]
    output = torch.zeros(batch, channels, height * scale, width * scale, device=tensor.device, dtype=tensor.dtype)
    weights = torch.zeros_like(output)
    for top in h_starts:
        for left in w_starts:
            patch = tensor[..., top : top + tile, left : left + tile]
            prediction = model(patch)
            output[..., top * scale : (top + tile) * scale, left * scale : (left + tile) * scale] += prediction
            weights[..., top * scale : (top + tile) * scale, left * scale : (left + tile) * scale] += 1
    return output / weights


def image_paths(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    paths = [item for item in sorted(path.iterdir()) if item.suffix.lower() in IMAGE_EXTENSIONS]
    if not paths:
        raise RuntimeError(f"No supported images found in {path}")
    return paths


def read_image(path, device, dtype):
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=dtype)


def write_image(tensor, path):
    array = tensor.squeeze(0).permute(1, 2, 0).float().cpu().clamp(0, 1).numpy()
    Image.fromarray((array * 255.0).round().astype(np.uint8), mode="RGB").save(path)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 is supported only on CUDA")
    dtype = torch.float16 if args.fp16 else torch.float32

    model = build_nous_x4()
    model.load_state_dict(load_checkpoint(args.checkpoint), strict=True)
    model.eval().to(device=device, dtype=dtype)
    args.output.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for source in image_paths(args.input):
            tensor = read_image(source, device, dtype)
            padded, height, width = pad_to_window(tensor)
            prediction = tiled_forward(model, padded, scale=4, tile=args.tile, overlap=args.overlap)
            prediction = prediction[..., : height * 4, : width * 4]
            destination = args.output / f"{source.stem}.png"
            write_image(prediction, destination)
            print(f"{source} -> {destination}")


if __name__ == "__main__":
    main()
