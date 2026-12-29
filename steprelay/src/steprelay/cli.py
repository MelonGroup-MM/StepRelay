"""Single-node launcher for the two supported image-to-video pipelines."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from . import __version__
from .devices import device_plan


def _wan_config():
    spec = find_spec("solar")
    if spec is not None and spec.origin:
        path = (
            Path(spec.origin).resolve().parents[1]
            / "configs/solar_wm/wan22_ti2v_5b/infer_stage2_sgf_81f.yaml"
        )
        if path.is_file():
            return path
    raise ValueError(
        "pass --config with the upstream infer_stage2_sgf_81f.yaml or put the SolarWM checkout on PYTHONPATH"
    )


def _exists(path, label, directory=False):
    if path is None or not (Path(path).is_dir() if directory else Path(path).is_file()):
        raise ValueError(
            f"{label} must point to an existing {'directory' if directory else 'file'}: {path}"
        )


def _preflight(model, base, checkpoint, image, condition, camera, config, gpus, latents_only):
    import torch

    visible = torch.cuda.device_count()
    if visible < gpus:
        raise ValueError(
            f"need {gpus} visible CUDA devices, found {visible}. Check CUDA_VISIBLE_DEVICES."
        )
    wan = model == "wan"
    _exists(checkpoint, "checkpoint", directory=not wan)
    if condition is not None:
        _exists(condition, "condition")
    else:
        _exists(image, "image")
        if wan and camera:
            _exists(camera, "camera")
    deps = ["safetensors", "numpy", "solar" if wan else "minwm"]
    if not latents_only or not condition:
        _exists(base, "base", directory=True)
        _exists(Path(base) / ("vae/Wan2.2_VAE.pth" if wan else "vae"), "VAE", directory=not wan)
    if condition is None:
        deps.append("PIL")
        if wan:
            _exists(Path(base) / "tokenizer", "Wan tokenizer", directory=True)
            _exists(
                Path(base) / "text_encoder/models_t5_umt5-xxl-enc-bf16.pth", "Wan text encoder"
            )
        else:
            for part in ("text_encoder/llm", "vision_encoder/siglip"):
                _exists(Path(base) / part, part, directory=True)
    if not latents_only:
        deps.extend(["imageio", "imageio_ffmpeg"])
    missing = [dep for dep in deps if find_spec(dep) is None]
    if missing:
        raise ValueError(
            "missing modules: "
            + ", ".join(missing)
            + ". Install the upstream model and steprelay-video[run] in this environment."
        )
    if wan:
        if config is None:
            config = _wan_config()
        _exists(config, "config")
    return config


def _execute(title, args):
    print(f"[StepRelay] {title}", file=sys.stderr, flush=True)
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


def _check_output(path, shape=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"worker did not write {path.name}")
    if shape is not None:
        import torch
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as tensors:
            if "z" not in tensors.keys() or tuple(tensors.get_slice("z").get_shape()) != shape:
                raise ValueError(f"{path.name} must contain a BTCHW tensor z of shape {shape}")
            z = tensors.get_tensor("z")
            if not z.is_floating_point() or not torch.isfinite(z).all():
                raise ValueError(f"{path.name} contains non-floating or non-finite latents")


def _compare_first_chunk(folder, chunk_size):
    """Both schedules start without history, so their first chunks should agree."""
    import math

    import torch
    from safetensors import safe_open

    def first(name):
        with safe_open(folder / f"{name}.safetensors", framework="pt", device="cpu") as f:
            return f.get_slice("z")[:, :chunk_size]

    candidate, standard = first("candidate"), first("standard")
    diff = (candidate.double() - standard.double()).abs().max().item()
    if not math.isfinite(diff):
        raise ValueError("non-finite latents in the first chunk")
    exact = torch.equal(candidate, standard)
    if not exact:
        print(
            f"[StepRelay] First chunks differ (max absolute difference {diff:.6g}). "
            "Check inputs, random draws, precision and kernels before interpreting delta_R.",
            file=sys.stderr,
        )
    return {"exact_match": exact, "max_abs_diff": diff}


def _benchmark_summary(stage, paired):
    results = {}
    for name in ("standard", "candidate"):
        path = stage / (name + ".timing.json")
        results[name] = json.loads(path.read_text(encoding="utf-8"))
        path.unlink()
    results["speedup"] = results["standard"]["median_s"] / results["candidate"]["median_s"]
    results["first_chunk_exact"] = paired["exact_match"]
    print(
        f"[StepRelay] Denoising only: {results['standard']['median_s']:.3f}s serial, "
        f"{results['candidate']['median_s']:.3f}s candidate, {results['speedup']:.2f}x",
        file=sys.stderr,
    )
    if results["speedup"] <= 1:
        print(
            "[StepRelay] No measured speedup. Prefer standard decoding for latency "
            "on this workload (--gpus 1 --offset 3 without --benchmark or --compare).",
            file=sys.stderr,
        )
    return results


def generate(
    model,
    *,
    checkpoint=None,
    out=None,
    base=None,
    image=None,
    prompt=None,
    camera=None,
    condition=None,
    config=None,
    gpus="auto",
    seed=42,
    offset=0,
    compare=False,
    latents_only=False,
    dry_run=False,
    preflight=False,
    benchmark=False,
    wan_optimizations="auto",
    stock_reference=False,
):
    """Run an isolated local model workflow and return its output directory.

    Pass either an image and prompt or an existing safetensors condition file.
    The process owns worker launch. Do not call it from inside torchrun.
    """
    if any(type(v) is not bool for v in (compare, latents_only, dry_run, preflight, benchmark)):
        raise ValueError(
            "compare, latents_only, dry_run, preflight and benchmark must be booleans"
        )
    if dry_run and preflight:
        raise ValueError("choose either dry_run or preflight")
    from .adapters.wan_fast import check_mode

    check_mode(wan_optimizations)
    if type(stock_reference) is not bool:
        raise ValueError("stock_reference must be a boolean")
    if model != "wan" and (stock_reference or wan_optimizations != "auto"):
        raise ValueError("Wan optimizations and stock reference require the wan model")
    compare = compare or benchmark
    if stock_reference and not compare:
        raise ValueError("use --stock-reference with --benchmark or --compare")
    preview = dry_run and not any(
        (checkpoint, out, condition, image, base, prompt, camera, config)
    )
    if not preview and (not checkpoint or not out):
        raise ValueError("supply checkpoint and a new output directory")
    if type(offset) is not int or offset not in range(4) or (compare and offset == 3):
        raise ValueError("use offset 0..3, or 0..2 when comparing against offset 3")
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("seed must be an integer between 0 and 2**53 - 1")
    if condition is not None:
        if any(v is not None for v in (image, prompt, camera)):
            raise ValueError("condition already contains the image, prompt and camera")
    elif not preview and (image is None or not isinstance(prompt, str) or not prompt.strip()):
        raise ValueError("supply image and prompt, or use condition")
    if not preview and not base and (not condition or not latents_only):
        raise ValueError("base is required for image encoding or video decoding")
    if model != "wan" and config:
        raise ValueError("config is only used with wan")
    if "LOCAL_RANK" in os.environ:
        raise ValueError("run this launcher directly, outside torchrun")
    wan = model == "wan"
    stem = "steprelay.runners."
    io = stem + ("wan_io" if wan else "minwm_io")
    worker = stem + ("solar_wan" if wan else "minwm_hunyuan")
    folder = Path(out) if out else None
    plan = device_plan(model, gpus=gpus, offset=offset)
    gpus = plan["gpus"]
    frames, block = (21, 3) if wan else (20, 4)
    manifest = {
        "schema": "steprelay.run.v1",
        "steprelay_version": __version__,
        **plan,
        "offset": offset,
        "seed": seed,
        "benchmark_requested": benchmark,
        "paired": compare,
        "video": not latents_only,
        "layout": "BTCHW",
        "latent_frames": frames,
        "chunk_size": block,
        "vae_stride": 4,
        "decoded_frames": 1 + 4 * (frames - 1),
    }
    if wan:
        manifest["wan_optimizations"] = {"candidate": wan_optimizations}
        if compare:
            manifest["wan_optimizations"]["standard"] = (
                "off" if stock_reference else wan_optimizations
            )
    if dry_run:
        print(json.dumps(manifest, indent=2))
        return folder
    for note in plan["notes"]:
        print(f"[StepRelay] {note}", file=sys.stderr)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f"choose a new output directory, {folder} already exists")
    config = _preflight(
        model, base, checkpoint, image, condition, camera, config, gpus, latents_only
    )
    if preflight:
        print(json.dumps({**manifest, "preflight": "passed"}, indent=2))
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Isolate encoders and the VAE from the DiT workers to release VRAM between phases.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".steprelay-") as tmp:
        stage = Path(tmp)
        if condition is None:
            condition = stage / "condition.safetensors"
            args = [
                io,
                "prepare",
                "--base",
                base,
                "--image",
                image,
                "--prompt",
                prompt,
                "--out",
                condition,
            ]
            if camera is not None:
                args.extend(["--camera", camera])
            _execute("Encoding the first frame and prompt", args)
            _check_output(condition)
        runs = [("candidate", gpus, offset)]
        if compare:
            runs.append(("standard", 1, 3))
        for name, workers, m in runs:
            args = [
                "torch.distributed.run",
                "--standalone",
                # Override multi-node PET_* settings inherited from cluster jobs.
                "--nnodes=1",
                "--node-rank=0",
                f"--nproc_per_node={workers}",
                "--module",
                worker,
                "--checkpoint",
                checkpoint,
                "--condition",
                condition,
                "--seed",
                seed,
                "--offset",
                m,
                "--out",
                stage / f"{name}.safetensors",
            ]
            if benchmark:
                args.extend(
                    [
                        "--warmup",
                        1,
                        "--repeats",
                        3,
                        "--timings",
                        stage / (name + ".timing.json"),
                    ]
                )
            if wan:
                mode = manifest["wan_optimizations"][name]
                args.extend(["--config", config, "--wan-optimizations", mode])
            _execute(f"Denoising {name} on {workers} GPU(s)", args)
            shape = (1, 21, 48, 30, 54) if wan else (1, 20, 32, 30, 52)
            _check_output(stage / f"{name}.safetensors", shape)
        if compare:
            manifest["first_chunk"] = _compare_first_chunk(stage, block)
        if benchmark:
            if wan:
                print(
                    "[StepRelay] Wan optimizations",
                    manifest["wan_optimizations"],
                    file=sys.stderr,
                )
            manifest["denoising"] = _benchmark_summary(stage, manifest["first_chunk"])
        if not latents_only:
            for name, _, _ in runs:
                _execute(
                    f"Decoding {name}",
                    [
                        io,
                        "decode",
                        "--base",
                        base,
                        "--latents",
                        stage / f"{name}.safetensors",
                        "--out",
                        stage / f"{name}.mp4",
                    ],
                )
                _check_output(stage / f"{name}.mp4")
        if image is not None:
            (stage / "condition.safetensors").unlink()
        (stage / "run.json").write_text(
            json.dumps(manifest, indent=2) + chr(10), encoding="utf-8"
        )
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        stage.rename(folder)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="steprelay-run",
        description="Generate a video from local model assets. Use a new output directory.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("model", choices=("wan", "hunyuan"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Wan live model.pt or minWM DMD directory",
    )
    p.add_argument("--base", type=Path, help="base model assets including VAE")
    p.add_argument("--config", type=Path, help="Wan upstream inference YAML, normally detected")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument(
        "--condition", type=Path, help="prepared model inputs instead of an image and prompt"
    )
    p.add_argument("--prompt")
    p.add_argument("--camera", help="Wan c2w NPZ (default static) or minWM path (default w*19)")
    p.add_argument(
        "--gpus",
        choices=("auto", "1", "2", "3", "4"),
        default="auto",
        help="default auto uses up to four visible GPUs. One GPU is for verification only",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="include --compare and time denoising after one warmup, three repeats per schedule",
    )
    p.add_argument(
        "--wan-optimizations",
        choices=("auto", "torch", "off"),
        default="auto",
        help="Wan BF16 inference. auto and torch use PyTorch caching when supported. off disables these optimizations.",
    )
    p.add_argument(
        "--stock-reference",
        action="store_true",
        help="disable Wan optimizations on the single-GPU reference only. Use with --benchmark or --compare.",
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--compare",
        action="store_true",
        help="also decode a fully committed reference from the same inputs",
    )
    p.add_argument("--latents-only", action="store_true")
    p.add_argument("--out", type=Path)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument(
        "--dry-run",
        action="store_true",
        help="show the plan without checking assets, starting workers or creating files",
    )
    checks.add_argument(
        "--preflight",
        action="store_true",
        help="check visible GPUs, required paths and modules without loading weights or launching workers",
    )
    args = p.parse_args(argv)
    if args.gpus != "auto":
        args.gpus = int(args.gpus)
    try:
        folder = generate(**vars(args))
    except subprocess.CalledProcessError as e:
        p.exit(
            1,
            f"model worker failed with exit status {e.returncode}. See its log above.{chr(10)}",
        )
    except (ValueError, OSError) as e:
        p.error(str(e))
    if not (args.dry_run or args.preflight):
        print(folder)


if __name__ == "__main__":
    main()
