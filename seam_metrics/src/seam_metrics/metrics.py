"""One-clip metrics. Every boundary is the index of the first new frame."""

from pathlib import Path

import numpy as np

# Latent frames and frames per chunk for the fixed model recipes.
VIDEO_PROFILES = {"wan": (21, 3), "hunyuan": (20, 4)}
# H3 has a partial last chunk and no fixed-stride pixel mapping.
PROFILES = {**VIDEO_PROFILES, "h3": (22, 5)}


def _positive(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(x)


def decoded_boundaries(latent_count, chunk_size, *, stride=4):
    """For a causal decoder with one first frame and stride frames thereafter."""
    stride = _positive(stride, "stride")
    size = _positive(chunk_size, "chunk_size")
    return [
        1 + (b - 1) * stride for b in range(size, _positive(latent_count, "latent_count"), size)
    ]


def _numpy(x):
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _frames(source, mode, layout, key):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".npy":
            source = np.load(path, allow_pickle=False, mmap_mode="r")
        elif path.suffix.lower() == ".safetensors":
            try:
                from safetensors import SafetensorError, safe_open
            except ImportError as e:
                raise ImportError("install seam-metrics[tensors] for safetensors") from e
            try:
                with safe_open(str(path), framework="numpy") as f:
                    if key not in f.keys():
                        raise ValueError(f"missing tensor {key!r} in {path.name}")
                    if f.get_slice(key).get_dtype() == "BF16":
                        # Preserve the IEEE exponent and high mantissa bits without torch.
                        from safetensors import deserialize

                        raw = dict(deserialize(path.read_bytes()))[key]
                        bits = np.frombuffer(raw["data"], dtype="<u2").astype(np.uint32)
                        source = (bits << 16).view(np.float32).reshape(raw["shape"])
                    else:
                        source = f.get_tensor(key)
            except SafetensorError as exc:
                raise ValueError(f"could not read {path.name}: {exc}") from exc
        else:
            if mode != "pixel" or layout is not None:
                raise ValueError("decoded video files require pixel mode and automatic layout")
            try:
                import av
            except ImportError as e:
                raise ImportError("install seam-metrics[video] for video inputs") from e
            with av.open(str(path)) as stream:
                if not stream.streams.video:
                    raise ValueError(f"no video stream in {path.name}")
                for frame in stream.decode(video=0):
                    yield frame.to_ndarray(format="rgb24").transpose(2, 0, 1)
            return
    x = _numpy(source)
    if layout is None:
        if x.ndim == 3:
            layout = "THW"
        else:
            layout = ("B" if x.ndim == 5 else "") + ("TCHW" if mode == "latent" else "THWC")
    layout = layout.upper()
    if len(layout) != x.ndim:
        raise ValueError("layout must match the input dimensions")
    if layout.startswith("B"):
        if len(x) != 1:
            raise ValueError(
                "pass one clip at a time, never average a batch before computing R"
            )
        x = x[0]
        layout = layout[1:]
    if layout == "THW":
        x = x[:, None]
    elif sorted(layout) == sorted("TCHW"):
        x = x.transpose(*(layout.index(c) for c in "TCHW"))
    else:
        raise ValueError("use THW or a permutation of TCHW with an optional leading B")
    if mode == "pixel" and x.shape[1] not in (1, 3):
        raise ValueError("pixel input must have one or three channels")
    yield from x


def _changes(source, mode, layout, key, crop, bands):
    last = None
    values = []
    for frame in _frames(source, mode, layout, key):
        if crop and mode == "pixel":
            frame = frame[:, crop:-crop, crop:-crop]
        if min(frame.shape) < 1:
            raise ValueError("empty image after cropping, set crop=0 for small inputs")
        if frame.dtype.kind not in "fui" and frame.dtype.name != "bfloat16":
            raise ValueError("frames must be real numeric arrays")
        frame = frame.astype(np.float32, copy=False)
        if not np.isfinite(frame).all():
            raise ValueError("non-finite input")
        if last is None and bands:
            h, w = frame.shape[-2:]
            r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w))
            masks = (r < 0.08, (r >= 0.08) & (r < 0.2), r >= 0.2)
        if last is not None:
            if last.shape != frame.shape:
                raise ValueError("frame geometry changed within clip")
            d = frame - last
            row = [float(np.mean(np.abs(d), dtype=np.float64))]
            if bands:
                power = np.sum(
                    np.abs(np.fft.fft2(d, axes=(-2, -1))) ** 2, axis=0, dtype=np.float64
                )
                row.extend(float(np.sqrt(power[m].sum())) for m in masks)
            values.append(row)
        last = frame
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("expected at least three frames and finite differences")
    return np.asarray(values), last.shape


def _ratio(column, indices, mask, mode, stride):
    cross = column[indices]
    if mode == "pixel":
        inside = (column[indices - stride] + column[indices + stride]) / 2
        if (inside == 0).any():
            raise ValueError(
                "zero motion at neighboring VAE transitions, pixel ratio undefined"
            )
        return float(np.mean(cross / inside)), inside
    mean = float(column[~mask].mean())
    return (float(cross.mean() / mean) if mean else None), np.full(len(indices), mean)


def evaluate(
    latents=None,
    *,
    video=None,
    reference=None,
    boundaries=None,
    chunk_size=None,
    profile=None,
    frequency_bands=False,
    layout=None,
    crop=12,
    stride=4,
    key="z",
    reference_key=None,
):
    """Measure one latent clip or decoded video. See README for normalization and units."""
    if (latents is None) == (video is None):
        raise ValueError("provide exactly one of latents or video")
    if reference_key is not None and reference is None:
        raise ValueError(
            "reference_key requires a reference. For two keys in one file, "
            "pass the same file as both inputs."
        )
    mode = "latent" if video is None else "pixel"
    source = latents if video is None else video
    expected = None
    if profile is not None:
        if not isinstance(profile, str) or profile not in PROFILES:
            raise ValueError("profile must be wan, hunyuan or h3")
        if boundaries is not None or chunk_size is not None or stride != 4:
            raise ValueError("profile fixes chunk geometry and VAE stride")
        if profile == "h3":
            if mode == "pixel":
                raise ValueError(
                    "h3 is latent-only. Supply explicit decoded boundaries for your VAE."
                )
            if layout is None:
                layout = "BCTHW"
        count, block = PROFILES[profile]
        if mode == "pixel":
            boundaries = decoded_boundaries(count, block)
            expected = 1 + 4 * (count - 1)
        else:
            expected = count
            chunk_size = block
    if (boundaries is None) == (chunk_size is None):
        raise ValueError("specify either boundaries or chunk_size")
    if mode == "pixel" and (frequency_bands or chunk_size is not None):
        raise ValueError("pixel mode needs explicit decoded boundaries and no frequency bands")
    if type(crop) is not int or crop < 0:
        raise ValueError("crop must be a nonnegative integer")
    stride = _positive(stride, "stride")
    values, geometry = _changes(source, mode, layout, key, crop, frequency_bands)
    n = len(values) + 1
    if expected is not None and n != expected:
        raise ValueError(
            f"{profile} profile requires {expected} {mode} frames, received {n}. Supply explicit boundaries for other lengths."
        )
    if boundaries is None:
        size = _positive(chunk_size, "chunk_size")
        boundaries = list(range(size, n, size))
    ref = None
    if reference is not None:
        ref, shape = _changes(
            reference, mode, layout, reference_key or key, crop, frequency_bands
        )
        if ref.shape != values.shape or shape != geometry:
            raise ValueError("reference and candidate must have matching clip shapes")
    return _score(values, ref, boundaries, mode, crop, stride)


def evaluate_changes(
    changes, *, boundaries, reference_changes=None, mode="latent", stride=4, crop=12
):
    """Score precomputed mean absolute changes for successive frames, without bands.

    Element i is the change from frame i to i+1. Pixel differences must already
    use the specified crop. A matching reference must share geometry and units.
    """
    if mode not in ("pixel", "latent"):
        raise ValueError("mode must be latent or pixel")
    if type(crop) is not int or crop < 0:
        raise ValueError("crop must be a nonnegative integer")

    def vector(source):
        data = np.asarray(source, dtype=np.float64)
        if data.ndim != 1 or data.size < 2 or not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("expected a vector of at least two finite nonnegative changes")
        return data[:, None]

    values = vector(changes)
    ref = None if reference_changes is None else vector(reference_changes)
    if ref is not None and values.shape != ref.shape:
        raise ValueError("reference changes must match the number of transitions")
    return _score(values, ref, boundaries, mode, crop, _positive(stride, "stride"))


def _score(values, ref, boundaries, mode, crop, stride):
    n = len(values) + 1
    frequency_bands = values.shape[1] > 1
    bounds = [_positive(i, "boundary") for i in boundaries]
    if not bounds or bounds != sorted(set(bounds)) or bounds[-1] >= n or len(bounds) == n - 1:
        raise ValueError(
            "need sorted unique boundaries in 1..T-1 and at least one interior transition"
        )
    idx = np.asarray(bounds) - 1
    mask = np.zeros(n - 1, dtype=bool)
    mask[idx] = True
    if mode == "pixel" and min(np.diff([0, *bounds, n])) <= stride:
        raise ValueError("each boundary needs two within-chunk neighbors at ±stride")
    result = dict(mode=mode, frames=n, boundaries=bounds, changes=values[:, 0].tolist())
    if mode == "pixel":
        result.update(crop=crop, stride=stride)
    names = ["R", "low", "mid", "high"]

    def measure(v):
        ratios = {}
        for i, column in enumerate(v.T):
            score, denom = _ratio(column, idx, mask, mode, stride)
            ratios[names[i]] = score
            if i == 0:
                if score is None:
                    raise ValueError("zero within-chunk motion, seam ratio undefined")
                ratios["boundary"] = float(column[idx].mean())
                ratios["within"] = float(denom.mean())
                ratios["per_boundary"] = (column[idx] / denom).tolist()
        return ratios

    metrics = measure(values)
    result.update(metrics)
    if ref is not None:
        base = measure(ref)
        result["reference_R"] = base["R"]
        result["reference_boundary"] = base["boundary"]
        result["reference_within"] = base["within"]
        result["delta_R"] = metrics["R"] - base["R"]
        result["reference_changes"] = ref[:, 0].tolist()
        result["reference_per_boundary"] = base["per_boundary"]
        result["delta_per_boundary"] = [
            a - b for a, b in zip(metrics["per_boundary"], base["per_boundary"])
        ]
    if frequency_bands:
        result["bands"] = {}
        for name in names[1:]:
            item = {"R": result.pop(name)}
            if ref is not None:
                item["reference_R"] = base[name]
                item["delta_R"] = (
                    None if None in (item["R"], base[name]) else item["R"] - base[name]
                )
            result["bands"][name] = item
    return result


def seam_ratio(latents, **kwargs):
    return evaluate(latents, **kwargs)["R"]


def excess_seam_ratio(latents, reference, **kwargs):
    if reference is None:
        raise ValueError("excess seam ratio requires a reference")
    return evaluate(latents, reference=reference, **kwargs)["delta_R"]
