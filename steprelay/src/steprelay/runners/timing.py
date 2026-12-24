"""Time complete denoising calls while excluding setup, file I/O and codecs."""

import json
import time
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist


def add_timing_args(parser):
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timings", type=Path)


def denoise(fn, args, device, *, optimization_mode=None):
    """All ranks time the same repeats. The slowest rank determines each latency."""
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("repeats must be positive and warmup nonnegative")
    timed = args.timings is not None or args.repeats > 1 or args.warmup > 0
    if not timed:
        return fn()
    parallel = dist.is_initialized() and dist.get_world_size() > 1
    for _ in range(args.warmup):
        fn()
    samples = []
    peak_bytes = 0
    for _ in range(args.repeats):
        # Release the previous return value before measuring another request.
        result = None
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        if parallel:
            dist.barrier(device_ids=[device.index])
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
        if parallel:
            slowest = torch.tensor(elapsed, device=device, dtype=torch.float64)
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            elapsed = slowest.item()
        samples.append(elapsed)
    if parallel:
        maximum = torch.tensor(peak_bytes, device=device, dtype=torch.int64)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        peak_bytes = maximum.item()
    if not parallel or dist.get_rank() == 0:
        seconds = median(samples)
        print(f"Median denoising time {seconds:.3f} s, runs {samples}")
        if args.timings:
            record = {
                "warmup": args.warmup,
                "samples_s": samples,
                "median_s": seconds,
                "peak_allocated_bytes": peak_bytes,
                "device": torch.cuda.get_device_name(device),
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
            }
            if optimization_mode is not None:
                record["optimizations"] = optimization_mode
            args.timings.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    return result
