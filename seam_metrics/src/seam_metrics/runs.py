"""Validated evaluation of self-contained StepRelay output directories."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .metrics import VIDEO_PROFILES, evaluate


def _positive_time(value):
    return type(value) in (int, float) and np.isfinite(value) and value > 0


def _timing_protocol(values, key):
    """Check the optional fields recorded by the benchmark runner."""
    protocol = {}
    for field in ("device", "torch_version", "cuda_version"):
        value = values.get(field)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid {key} {field}")
            protocol[field] = value
    if "warmup" in values:
        warmup = values["warmup"]
        if type(warmup) is not int or warmup < 0:
            raise ValueError(f"invalid {key} warmup")
        protocol["warmup"] = warmup
    if "samples_s" in values:
        samples = values["samples_s"]
        if (
            not isinstance(samples, list)
            or not samples
            or not all(map(_positive_time, samples))
        ):
            raise ValueError(f"invalid {key} denoising samples")
        if not np.isclose(values["median_s"], np.median(samples), rtol=1e-5, atol=0):
            raise ValueError(f"{key} denoising median disagrees with recorded samples")
        protocol["repeats"] = len(samples)
    return protocol


def _manifest(root):
    manifest = root / "run.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("expected a run directory with a regular run.json file")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "steprelay.run.v1":
        raise ValueError("expected a steprelay.run.v1 manifest")
    model = data.get("model")
    if not isinstance(model, str) or model not in VIDEO_PROFILES:
        raise ValueError("unsupported run model")
    count, block = VIDEO_PROFILES[model]
    expected = {
        "latent_frames": count,
        "chunk_size": block,
        "decoded_frames": 1 + 4 * (count - 1),
        "layout": "BTCHW",
        "vae_stride": 4,
    }
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("manifest geometry is inconsistent with the selected model")
    if type(data.get("paired")) is not bool or type(data.get("video")) is not bool:
        raise ValueError("invalid pairing or video flag")
    offset = data.get("offset")
    if type(offset) is not int or offset not in range(4) or (data["paired"] and offset == 3):
        raise ValueError("inconsistent schedule in manifest")
    if "gpus" in data and (type(data["gpus"]) is not int or data["gpus"] < 1):
        raise ValueError("gpus must be a positive integer")
    if "first_chunk" in data:
        first = data["first_chunk"]
        if (
            not data["paired"]
            or not isinstance(first, dict)
            or type(first.get("exact_match")) is not bool
        ):
            raise ValueError("invalid first_chunk diagnostic")
    if "denoising" in data:
        timings = data["denoising"]
        speedup = timings.get("speedup") if isinstance(timings, dict) else None
        if not data["paired"] or not _positive_time(speedup):
            raise ValueError("invalid denoising speedup")
        if "standard" in timings or "candidate" in timings:
            for key in ("standard", "candidate"):
                values = timings.get(key)
                seconds = values.get("median_s") if isinstance(values, dict) else None
                if not _positive_time(seconds):
                    raise ValueError(f"invalid {key} denoising time")
                if "peak_allocated_bytes" in values:
                    peak = values["peak_allocated_bytes"]
                    if type(peak) is not int or peak < 0:
                        raise ValueError(f"invalid {key} peak memory")
            ratio = timings["standard"]["median_s"] / timings["candidate"]["median_s"]
            if not np.isclose(speedup, ratio, rtol=1e-5, atol=0):
                raise ValueError("denoising speedup disagrees with recorded times")
            for key in ("standard", "candidate"):
                if timings[key].get("optimizations", "off") not in (
                    "triton",
                    "torch",
                    "indices",
                    "off",
                ):
                    raise ValueError("invalid optimization mode")
    return data


def evaluate_run(directory, *, frequency_bands=True, crop=12):
    """Evaluate the latent and optional decoded outputs without importing torch."""
    root = Path(directory)
    data = _manifest(root)
    model = data["model"]
    modes = {"latent": "safetensors"}
    if data["video"]:
        modes["pixel"] = "mp4"
    results = {key: data[key] for key in ("model", "paired", "offset")}
    if "gpus" in data:
        results["gpus"] = data["gpus"]
    if "first_chunk" in data:
        results["first_chunk_exact"] = data["first_chunk"]["exact_match"]
    if "denoising" in data:
        results["denoising_speedup"] = data["denoising"]["speedup"]
        if "standard" in data["denoising"]:
            protocol = {}
            for key in ("standard", "candidate"):
                values = data["denoising"][key]
                for field, value in _timing_protocol(values, key).items():
                    if protocol.setdefault(field, value) != value:
                        raise ValueError(f"standard and candidate disagree on {field}")
                results[key + "_s"] = values["median_s"]
                results[key + "_denoising_fps"] = data["decoded_frames"] / values["median_s"]
                if "peak_allocated_bytes" in values:
                    results[key + "_peak_gib"] = values["peak_allocated_bytes"] / 2**30
                if "optimizations" in data["denoising"][key]:
                    results[key + "_optimizations"] = data["denoising"][key]["optimizations"]
            if protocol:
                results["timing_protocol"] = protocol
    for mode, extension in modes.items():

        def artifact(name, ext=extension):
            path = root / (name + "." + ext)
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"missing or linked run artifact: {path.name}")
            return path

        src = artifact("candidate")
        ref = artifact("standard") if data["paired"] else None
        if mode == "latent":
            results[mode] = evaluate(
                src,
                reference=ref,
                profile=model,
                layout="BTCHW",
                frequency_bands=frequency_bands,
            )
        else:
            results[mode] = evaluate(video=src, reference=ref, profile=model, crop=crop)
    return results


def _aggregate(rows):
    out = {"clips": len(rows), "mean_R": float(np.mean([r["R"] for r in rows.values()]))}
    if "delta_R" in next(iter(rows.values())):
        delta = np.asarray([r["delta_R"] for r in rows.values()])
        out["mean_reference_R"] = float(np.mean([r["reference_R"] for r in rows.values()]))
        out["mean_delta_R"] = float(delta.mean())
        if len(delta) > 1:
            rng = np.random.default_rng(42)
            draws = [rng.choice(delta, len(delta)).mean() for _ in range(5000)]
            out["paired_clip_ci95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    if "bands" in next(iter(rows.values())):
        out["bands"] = {}
        for band in ("low", "mid", "high"):
            out["bands"][band] = {}
            for key in next(iter(rows.values()))["bands"][band]:
                valid = [
                    r["bands"][band][key]
                    for r in rows.values()
                    if r["bands"][band][key] is not None
                ]
                out["bands"][band][key] = dict(
                    mean=float(np.mean(valid)) if valid else None, n=len(valid)
                )
    return out


def evaluate_batch(latents=None, *, videos=None, reference=None, boundaries=None, **options):
    """Score named inputs or a five-dimensional batch with a leading batch axis.

    Mapping keys identify clips. The same keys must occur on both sides.
    Tensors and arrays are processed one clip at a time without batch averaging.
    """
    if (latents is None) == (videos is None):
        raise ValueError("provide exactly one of latents or videos")
    source = latents if videos is None else videos

    def unpack(batch):
        if isinstance(batch, Mapping):
            if not batch or not all(isinstance(k, str) and k for k in batch):
                raise ValueError("provide a nonempty mapping with string clip IDs")
            return batch
        if getattr(batch, "ndim", None) != 5 or len(batch) == 0:
            raise ValueError("use a mapping of clip IDs or a 5D tensor with leading batch axis")
        if options.get("layout") and not options["layout"].upper().startswith("B"):
            raise ValueError("batch layout must start with B")
        return {str(i): batch[i : i + 1] for i in range(len(batch))}

    clips = unpack(source)
    refs = None
    if reference is not None:
        if isinstance(reference, Mapping) != isinstance(source, Mapping):
            raise ValueError(
                "candidate and reference must both use mappings or both use batches"
            )
        refs = unpack(reference)
        if clips.keys() != refs.keys():
            missing = sorted(clips.keys() - refs.keys())
            extras = sorted(refs.keys() - clips.keys())
            raise ValueError(
                f"unmatched clip IDs. Missing references {missing[:3]}, extra references {extras[:3]}"
            )
        for name, ref in refs.items():
            if ref is None:
                raise ValueError(f"{name}: missing reference in paired batch")
    if isinstance(boundaries, Mapping) and boundaries.keys() != clips.keys():
        raise ValueError("boundary map must match the clip IDs")
    rows = {}
    for name, src in clips.items():
        args = {"latents" if videos is None else "video": src}
        try:
            rows[name] = evaluate(
                **args,
                reference=refs[name] if refs is not None else None,
                boundaries=boundaries[name] if isinstance(boundaries, Mapping) else boundaries,
                **options,
            )
        except (ValueError, TypeError, KeyError, OSError) as err:
            raise ValueError(f"{name}: {err}") from err
    return {"summary": _aggregate(rows), "clips": rows}


def _folders(parent):
    folders = sorted(
        f for f in Path(parent).iterdir() if f.is_dir() and not f.name.startswith(".")
    )
    if not folders or any(f.is_symlink() for f in folders):
        raise ValueError("expected a directory of regular run folders")
    return folders


def evaluate_runs(parent, *, frequency_bands=True, crop=12):
    """Score all direct, non-hidden run folders under parent as one experiment."""
    folders = _folders(parent)
    keys = ("model", "paired", "offset", "video")
    settings = {
        tuple(_manifest_data[k] for k in keys) for _manifest_data in map(_manifest, folders)
    }
    if len(settings) != 1:
        raise ValueError(
            "keep model, pairing, schedule and video settings consistent across runs"
        )
    clips = {}
    for folder in folders:
        try:
            clips[folder.name] = evaluate_run(
                folder, frequency_bands=frequency_bands, crop=crop
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{folder.name}: {exc}") from exc
    summary = {
        mode: _aggregate({k: v[mode] for k, v in clips.items()})
        for mode in ("latent", "pixel")
        if mode in clips[folders[0].name]
    }
    # Speedups are paired per request. Never pool timings from different worker counts.
    modes = {
        (r.get("candidate_optimizations"), r.get("standard_optimizations"))
        for r in clips.values()
        if "denoising_speedup" in r
    }
    if len(modes) > 1:
        raise ValueError("keep benchmark optimization modes consistent across runs")
    by_gpus = {}
    protocols = {}
    for name, record in clips.items():
        if "denoising_speedup" in record and "gpus" in record:
            gpus = record["gpus"]
            protocol = record.get("timing_protocol")
            if protocols.setdefault(gpus, protocol) != protocol:
                raise ValueError(f"{name}: inconsistent timing protocol for {gpus} GPUs")
            by_gpus.setdefault(gpus, []).append(record["denoising_speedup"])
    if by_gpus:
        summary["timing_by_gpus"] = {
            str(gpus): {"clips": len(samples), "median_speedup": float(np.median(samples))}
            for gpus, samples in sorted(by_gpus.items())
        }
    return {**dict(zip(keys, settings.pop())), "summary": summary, "clips": clips}
