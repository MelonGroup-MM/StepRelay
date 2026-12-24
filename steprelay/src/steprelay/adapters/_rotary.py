"""Optional Wan batch-one contiguous RoPE. Keep fp64 products and BF16 output."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X, Phase, Out, n_pairs, width: tl.constexpr, heads: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_pairs
    idx = (offset // (heads * width)) * width + offset % width
    a = tl.load(X + 2 * offset, mask, 0.0).to(tl.float64)
    b = tl.load(X + 2 * offset + 1, mask, 0.0).to(tl.float64)
    c = tl.load(Phase + 2 * idx, mask, 0.0)
    s = tl.load(Phase + 2 * idx + 1, mask, 0.0)
    real = a * c - b * s
    imag = a * s + b * c
    tl.store(Out + 2 * offset, real.to(tl.float32), mask)
    tl.store(Out + 2 * offset + 1, imag.to(tl.float32), mask)


def rotate(x, phase):
    assert x.shape[0] == 1 and x.shape[-1] == 128 and x.dtype == torch.bfloat16
    assert phase.dtype == torch.complex128 and phase.is_contiguous()
    assert phase.shape == (x.shape[1], 1, 64)
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel() // 2
    block = 512
    _rotate[(triton.cdiv(n, block),)](
        x, torch.view_as_real(phase), out, n, 64, x.shape[-2], BLOCK=block
    )
    return out
