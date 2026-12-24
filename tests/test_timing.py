"""CPU checks for the benchmark accounting, independent of the CUDA allocator."""

import json
from types import SimpleNamespace

import pytest
import torch
from steprelay.runners import timing


@pytest.mark.parametrize("workers", [1, 3])
def test_timing_scope_and_worker_maximum(tmp_path, monkeypatch, workers):
    runs = []
    resets = []
    file = tmp_path / "timing.json"
    args = SimpleNamespace(warmup=1, repeats=3, timings=file)
    clock = iter([0, 3, 4, 5, 6, 8])
    monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda _: resets.append(len(runs))
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "test")
    allocations = iter([30, 100, 55])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: next(allocations))
    monkeypatch.setattr(timing.dist, "is_initialized", lambda: workers > 1)
    monkeypatch.setattr(timing.dist, "get_world_size", lambda: workers)
    monkeypatch.setattr(timing.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(timing.dist, "barrier", lambda device_ids: None)

    def reduce(value, op):
        assert op == timing.dist.ReduceOp.MAX
        if value.dtype == torch.int64:
            assert value.item() == 100
            value.fill_(200)
        else:
            value.add_(1)

    monkeypatch.setattr(timing.dist, "all_reduce", reduce)

    def generate():
        runs.append(len(runs))
        return runs[-1]

    assert timing.denoise(generate, args, torch.device("cpu")) == 3
    data = json.loads(file.read_text())
    assert resets == [1, 2, 3]
    assert data["median_s"] == (3 if workers > 1 else 2)
    assert data["peak_allocated_bytes"] == (200 if workers > 1 else 100)
    assert data["device"] == "test"
    assert len(data["samples_s"]) == 3
    args.warmup, args.repeats, args.timings = 0, 1, None
    assert timing.denoise(generate, args, torch.device("cpu")) == 4
    assert resets == [1, 2, 3]
