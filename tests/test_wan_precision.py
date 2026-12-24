"""The public SolarWM inference path uses two different timestep dtypes."""

from types import SimpleNamespace

import pytest
import torch
from steprelay.adapters import SolarWan


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_generation_timestep_precision(dtype):
    seen = []

    def record(label, t):
        seen.append((label, t.dtype, t.flatten().tolist()))

    def forward(x, chunk, t, history, commit):
        record("commit" if commit else "denoise", t)
        return x

    def convert(x, flow, t):
        record("x0", t)
        return flow

    def add_noise(x, eps, t):
        record("renoise", t)
        return x

    student = SimpleNamespace(
        flow_to_x0=convert, scheduler=SimpleNamespace(add_noise=add_noise)
    )
    runtime = SimpleNamespace(
        student=student,
        denoising_steps=(937.5, 833.25),
        config={
            "model": {
                "num_frame_per_block": 3,
                "frame_sequence_length": 1,
                "local_attn_size": 6,
            }
        },
    )
    x = torch.ones(1, 3, 1, 1, 1, dtype=dtype)
    adapter = SolarWan(runtime, {}, {}, x[:, :1])
    adapter._forward = forward
    adapter.kv = [{"k": x, "v": x}]
    prediction = adapter.denoise(x, 0, 0, [])
    adapter.encode(prediction.clean, 0, 0, [])
    current = torch.tensor([0, 937.5, 937.5], dtype=dtype).tolist()
    assert seen == [
        ("denoise", dtype, current),
        ("x0", dtype, current),
        ("renoise", torch.float32, [0, 833.25, 833.25]),
        ("commit", dtype, [0, 0, 0]),
    ]
