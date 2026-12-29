"""Check the installed scheduler on 2–4 GPUs with torchrun. No checkpoint needed."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from steprelay import KVCache, accelerate


class Tiny:
    num_steps = 4
    chunk_size = 2

    def __init__(self, dtype):
        self.dtype = dtype

    def denoise_step(self, x, ctx):
        shift = 0.0
        if ctx.cache is not None:
            assert ctx.cache.dtype == self.dtype
            shift = ctx.cache.float().mean(1, keepdim=True)
        clean = x * 0.5 + shift * 0.1 + ctx.step
        return clean, clean + ctx.randn_like(clean)

    def encode_clean(self, x, ctx):
        return x.to(dtype=self.dtype)


def check():
    count = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for offset in range(4):
            opts = dict(offset=offset, window=2, cache=KVCache.tensor())
            model = Tiny(dtype)
            local = accelerate(model, **opts)
            parallel = accelerate(model, distributed=True, **opts)
            for chunks in (1, 7):
                z = torch.randn(2, chunks * 2, 4, 8, 8, device="cuda", dtype=torch.float32)
                dist.broadcast(z, 0)
                expected = local.generate(z, seed=17)
                out = parallel.generate(z, seed=17)
                assert torch.equal(expected, out), (dist.get_rank(), offset, chunks, dtype)
                count += 1
    if dist.get_rank() == 0:
        print(f"{count} exact matches on {dist.get_world_size()} GPUs")


if __name__ == "__main__":
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    if not 2 <= workers <= 4 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != workers:
        raise SystemExit("Use torchrun with 2–4 GPUs on one node. See docs/validation.md.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(1234)
        check()
    finally:
        dist.destroy_process_group()
