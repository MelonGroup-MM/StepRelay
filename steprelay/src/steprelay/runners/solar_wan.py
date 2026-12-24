"""SolarWM Wan2.2-5B SGF inference with the upstream runtime and prepared input tensors."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from solar.backends.wan22.runtime.stage2 import (
    Wan5BStage2Runtime,
    build_diffusion_architecture,
    initialize_torchrun,
    load_role_checkpoint,
    verify_role_checkpoint,
)
from solar.backends.wan22.sgf import RoleInitialization, warp_denoising_steps
from solar.config import load_config
from torch import distributed as dist

from steprelay import accelerate
from steprelay.adapters.wan_fast import resolve_mode
from steprelay.runners.timing import add_timing_args, denoise


class Inference:
    """Use the runtime's cache allocation without loading teacher or critic."""

    _root = staticmethod(Wan5BStage2Runtime._root)
    _kv_cache_allocator = None
    _crossattn_cache_allocator = None
    allocate_kv_cache = Wan5BStage2Runtime.allocate_kv_cache
    allocate_crossattn_cache = Wan5BStage2Runtime.allocate_crossattn_cache

    def __init__(self, config, checkpoint, device):
        self.config = config
        with torch.device(device):
            self.student = build_diffusion_architecture(config)
        init = RoleInitialization(
            role="student",
            path=str(checkpoint.resolve()),
            weights="live",
            expected_stage="stage2",
            expected_objective="flow_matching",
            camera_translation_transform=config["model"]["camera_translation_transform"],
        )
        dropped, _ = load_role_checkpoint(
            initialization=init, receipt=verify_role_checkpoint(init), diffusion=self.student
        )
        if dropped:
            raise ValueError(f"Unexpected checkpoint entries: {dropped}")
        self.student.module.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        self.denoising_steps = warp_denoising_steps(
            config["train"]["denoising_step_list"],
            self.student.scheduler.timesteps.to(device),
            num_train_timesteps=config["train"]["num_train_timesteps"],
        )


@contextmanager
def attention_backend():
    """Support upstream revisions whose fixed-length cross-attention calls FA directly."""
    from solar.backends.wan22.runtime.modeling import attention, model

    original = getattr(model, "flash_attention", None)
    if original is None or attention.FLASH_ATTN_2_AVAILABLE or attention.FLASH_ATTN_3_AVAILABLE:
        yield
        return

    def fixed_length(q, k, v, *, k_lens=None):
        if k_lens is not None:
            raise ValueError("Install FlashAttention for variable length text")
        return attention.attention(q, k, v)

    model.flash_attention = fixed_length
    try:
        yield
    finally:
        model.flash_attention = original


@attention_backend()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--condition",
        required=True,
        help="safetensors with first_latent, prompt_embeds, K and viewmats",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--wan-optimizations", choices=("auto", "torch", "off"), default="auto")
    add_timing_args(p)
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        p.error("repeats must be positive and warmup nonnegative")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    initialize_torchrun(1)
    try:
        config = load_config(args.config, []).values
        runtime = Inference(config, args.checkpoint, device)
        data = load_file(args.condition, device=str(device))
        first = data["first_latent"]
        camera = {k: data[k] for k in ("K", "viewmats")}
        cond = {"prompt_embeds": data["prompt_embeds"]}
        inputs = dict(condition=cond, camera=camera, first_latent=first, seed=args.seed)
        pipe = accelerate(
            runtime,
            offset=args.offset,
            distributed=world > 1,
            wan_optimizations=args.wan_optimizations,
        )
        mode = resolve_mode(args.wan_optimizations, device, first.dtype)
        if rank == 0:
            print(f"[StepRelay] Wan optimization mode {mode}", flush=True)
        shape = (first.size(0), int(config["model"]["num_output_frames"]), *first.shape[2:])
        z = torch.randn(
            shape,
            dtype=first.dtype,
            device=device,
            generator=torch.Generator(device=device).manual_seed(args.seed),
        )
        result = denoise(
            lambda: pipe.generate(z, **inputs), args, device, optimization_mode=mode
        )
        if world == 1 or dist.get_rank() == 0:
            if not torch.isfinite(result).all():
                raise RuntimeError("non-finite output")
            save_file({"z": result.cpu()}, args.out)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
