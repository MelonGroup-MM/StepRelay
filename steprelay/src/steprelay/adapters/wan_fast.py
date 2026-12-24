"""Optional shared optimization for both decoders, limited to no-grad Wan inference.

The camera matrices are invariant over all blocks of one transformer call.
The standard contiguous RoPE grid also repeats. Do not reuse transformed
queries, keys or values, even when the coordinates are the same.
"""

from contextlib import contextmanager
from threading import RLock, get_ident

import torch

_PATCH_LOCK = RLock()


def check_mode(mode):
    if mode not in ("auto", "torch", "off"):
        raise ValueError("wan_optimizations must be auto, torch or off")
    return mode


def resolve_mode(mode, device, dtype):
    """Use a fused kernel only on recent NVIDIA GPUs with a compatible runtime."""
    check_mode(mode)
    if mode == "off" or device.type != "cuda" or dtype != torch.bfloat16 or torch.version.hip:
        return "off"
    if torch.is_inference_mode_enabled():
        return "indices"
    try:
        from solar.backends.wan22.runtime.modeling import camera_prope, causal_model
    except ImportError:
        return "indices"
    if not callable(getattr(causal_model, "echorope_apply", None)) or not callable(
        getattr(camera_prope, "_prepare_apply_fns_all_dim", None)
    ):
        return "indices"
    if mode == "auto" and torch.cuda.get_device_capability(device)[0] >= 8:
        try:
            from ._rotary import rotate
        except ImportError:
            return "torch"
        if callable(rotate):
            return "triton"
    return "torch"


def _tensor_key(t):
    if t is None:
        return None
    return (t.device, t.dtype, t.data_ptr(), t.shape, t.stride(), t._version)


@contextmanager
def position_cache(mode):
    """Temporarily wrap upstream functions for exactly one student forward."""
    if mode not in ("triton", "torch"):
        yield
        return
    from solar.backends.wan22.runtime.modeling import camera_prope, causal_model

    with _PATCH_LOCK, _patch(causal_model, camera_prope, mode == "triton"):
        yield


@contextmanager
def _patch(model, camera, fuse):
    owner = get_ident()
    if fuse:
        from ._rotary import rotate
    prepare = camera._prepare_apply_fns_all_dim
    original_rope = model.echorope_apply
    cameras, grids = {}, {}

    def prepare_once(*args, **kwargs):
        if (
            get_ident() != owner
            or args
            or not {"head_dim", "viewmats", "Ks"}.issubset(kwargs)
            or any(
                v is not None and k not in {"head_dim", "viewmats", "Ks"}
                for k, v in kwargs.items()
            )
        ):
            return prepare(*args, **kwargs)
        vm, k = kwargs["viewmats"], kwargs["Ks"]
        if vm is None or vm.is_inference() or (k is not None and k.is_inference()):
            return prepare(**kwargs)
        key = (kwargs["head_dim"], _tensor_key(vm), _tensor_key(k), torch.is_autocast_enabled())
        if key not in cameras:
            # Retain inputs as well, so the allocator cannot recycle an address.
            cameras[key] = (prepare(**kwargs), vm, k)
        return cameras[key][0]

    def rope(x, grid_sizes, freqs, start_frame=0, frame_indices=None, seq_offsets=None):
        if (
            get_ident() != owner
            or x.shape[0] != 1
            or freqs.is_inference()
            or x.shape[-1] % 2
            or freqs.dtype != torch.complex128
            or x.dtype != torch.bfloat16
            or frame_indices is not None
            or seq_offsets is not None
            or grid_sizes.device.type != "cpu"
        ):
            return original_rope(x, grid_sizes, freqs, start_frame, frame_indices, seq_offsets)
        f, h, w = grid_sizes[0].tolist()
        start = int(start_frame)
        length = f * h * w
        if length != x.shape[1] or min(f, h, w) <= 0 or start < 0 or start + f > len(freqs):
            return original_rope(x, grid_sizes, freqs, start_frame, frame_indices, seq_offsets)
        heads, width = x.shape[-2:]
        key = (_tensor_key(freqs), f, h, w, start, width)
        if key not in grids:
            c = width // 2
            ft, fh, fw = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
            phase = torch.cat(
                (
                    ft[start : start + f, None, None, :].expand(f, h, w, -1),
                    fh[None, :h, None, :].expand(f, h, w, -1),
                    fw[None, None, :w, :].expand(f, h, w, -1),
                ),
                -1,
            )
            grids[key] = (phase.reshape(length, 1, -1), freqs)
        if (
            fuse
            and x.is_cuda
            and width == 128
            and x.dtype == torch.bfloat16
            and freqs.dtype == torch.complex128
        ):
            return rotate(x, grids[key][0])
        # Match the original fp64 complex product and its final dtype conversion.
        values = torch.view_as_complex(x[0].to(torch.float64).reshape(length, heads, -1, 2))
        return torch.view_as_real(values * grids[key][0]).flatten(2).unsqueeze(0).type_as(x)

    try:
        camera._prepare_apply_fns_all_dim = prepare_once
        model.echorope_apply = rope
        yield
    finally:
        camera._prepare_apply_fns_all_dim = prepare
        model.echorope_apply = original_rope
        cameras.clear()
        grids.clear()
