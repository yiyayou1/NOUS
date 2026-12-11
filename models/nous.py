"""Model factory for the fixed x4 NOUS architecture reported in the paper."""

from .network_swinir import SwinIR


MSA_OPERATORS = ["wmsa", "dwconv3", "dwconv5", "dwconv3_dil2", "avgpool", "zero"]
MLP_OPERATORS = ["mlp", "geglu", "swiglu", "convffn_dw3", "convffn_dil2", "zero"]


def build_nous_x4():
    """Build fixed NOUS-x4 with DWConv5 and GEGLU in the last RSTB."""
    return SwinIR(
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
        enable_nas=True,
        nas_target_layers=[5],
        nas_share_alpha=False,
        nas_msa_ops=MSA_OPERATORS,
        nas_mlp_ops=MLP_OPERATORS,
        nas_tau_start=5.0,
        nas_tau_end=0.1,
        nas_tau_warmup=10000,
        nas_tau_decay_iters=200000,
        nas_topk_msa=2,
        nas_topk_mlp=2,
        nas_topk_tau_threshold=1.0,
        nas_hard=True,
        nas_hard_from_alpha=False,
        nas_fixed_msa_idx=[2] * 6,
        nas_fixed_mlp_idx=[1] * 6,
        nas_freeze_alpha_when_hard=True,
    )
