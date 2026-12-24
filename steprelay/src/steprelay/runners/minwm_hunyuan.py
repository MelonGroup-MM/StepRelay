"""Denoise one preconditioned minWM Action2V sample, locally or under torchrun."""

import argparse
import os

import torch
import torch.distributed as dist
from minwm.modeling.hy15 import ARHunyuanVideo_1_5_DiffusionTransformer
from safetensors.torch import load_file, save_file

from steprelay import accelerate
from steprelay.runners.timing import add_timing_args, denoise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Local Action2V DMD directory")
    p.add_argument("--condition", required=True, help="minWM conditioned batch, safetensors")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--frames", type=int, default=20, help="Latent frames, multiple of four")
    add_timing_args(p)
    args = p.parse_args()
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    parallel = int(os.getenv("WORLD_SIZE", "1")) > 1
    if parallel:
        dist.init_process_group("nccl", device_id=device)
    try:
        dtype = torch.bfloat16
        model, info = ARHunyuanVideo_1_5_DiffusionTransformer.from_pretrained(
            args.checkpoint,
            use_prope=True,
            num_frame_per_block=4,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            output_loading_info=True,
        )
        unused = {f"action_in.mlp.{i}.{kind}" for i in [0, 2] for kind in ["weight", "bias"]}
        if set(info.get("unexpected_keys", [])) - unused or any(
            info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError(f"Incompatible checkpoint: {info}")
        model.eval().requires_grad_(False).to(device)
        batch = load_file(args.condition, device=str(device))
        runner = accelerate(model, offset=args.offset, distributed=parallel)
        noise = torch.randn(
            (1, args.frames, 32, 30, 52),
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(args.seed),
        )
        result = denoise(lambda: runner.generate(noise, batch=batch), args, device)
        if not parallel or dist.get_rank() == 0:
            if not torch.isfinite(result).all():
                raise RuntimeError("non-finite output")
            save_file({"z": result.cpu()}, args.out)
    finally:
        if parallel:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
