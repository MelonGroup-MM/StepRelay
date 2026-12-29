"""Command-line evaluation for files and matched directories."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .metrics import PROFILES
from .report import rank_clips, write_csv, write_report, write_svg
from .runs import _folders, evaluate_batch, evaluate_run, evaluate_runs


def _emit(opts, result, clip):
    if opts.top:
        for row in rank_clips(result, clip=clip):
            if row["peak_rank"] <= opts.top:
                print(
                    f"{row['mode']} #{row['peak_rank']} {row['clip']!r}  "
                    f"peak {row['metric']}={row['peak']:+.4f}  frames {row['from_frame']} -> {row['to_frame']}  "
                    f"mean={row['mean']:+.4f}",
                    file=sys.stderr,
                )
    path = opts.out
    if opts.report:
        write_report(result, opts.report, clip=clip)
    elif path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".csv":
            write_csv(result, path, clip=clip)
        else:
            text = json.dumps(result, allow_nan=False, indent=2)
            path.write_text(text + chr(10), encoding="utf-8")
    if opts.report or path:
        rows = result.get("summary", result)
        if "mode" in rows:
            rows = {rows["mode"]: rows}
        elif "mean_R" in rows:
            rows = {next(iter(result["clips"].values()))["mode"]: rows}
        for mode in ("latent", "pixel"):
            if mode not in rows:
                continue
            row = rows[mode]
            label = "mean_" if "clips" in row else ""
            line = f"{mode}: {label}R={row[label + 'R']:.4f}"
            if label + "delta_R" in row:
                line += f"  {label}reference_R={row[label + 'reference_R']:.4f}"
                line += f"  {label}delta_R={row[label + 'delta_R']:+.4f}"
                if not label:
                    deltas = row["delta_per_boundary"]
                    idx = deltas.index(max(deltas))
                    line += f"  max_delta={deltas[idx]:+.4f} at frame {row['boundaries'][idx]}"
            if label:
                line += f"  clips={row['clips']}"
            print(line, file=sys.stderr)
        if "denoising_speedup" in result:
            print(f"Denoising speedup {result['denoising_speedup']:.2f}x", file=sys.stderr)
        for gpus, group in rows.get("timing_by_gpus", {}).items():
            print(
                f"{gpus} GPUs, median denoising speedup {group['median_speedup']:.2f}x "
                f"over {group['clips']} run(s)",
                file=sys.stderr,
            )
    else:
        print(json.dumps(result, allow_nan=False, indent=2))
    records = result.get("clips", {"input": result})
    failed = sum(record.get("first_chunk_exact") is False for record in records.values())
    if failed:
        print(
            f"Warning: first chunks differ in {failed} run(s). Check pairing and precision.",
            file=sys.stderr,
        )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="seam-eval",
        description="Measure chunk boundary changes in one clip or a directory.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run", type=Path, help="StepRelay output directory with run.json")
    inputs.add_argument("--runs", type=Path, help="parent directory of matched run folders")
    inputs.add_argument("--latents", type=Path, help=".npy or .safetensors file or directory")
    inputs.add_argument("--video", "--videos", type=Path, help="video file or directory")
    p.add_argument("--reference", type=Path, help="matching Standard file or directory")
    split = p.add_mutually_exclusive_group()
    split.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        help="fixed geometry (h3 uses 22 BCTHW latent frames only)",
    )
    split.add_argument("--chunk-size", type=int, help="regular latent chunk length")
    split.add_argument(
        "--boundaries", help="zero-based start indices as comma-separated integers or JSON file"
    )
    p.add_argument(
        "--bands",
        action="store_true",
        help="split latent differences into three spatial frequency bands",
    )
    p.add_argument("--layout", help="e.g. TCHW, BTCHW, BCTHW, THWC")
    p.add_argument("--key", default="z")
    p.add_argument("--reference-key")
    p.add_argument("--crop", type=int, default=12, help="pixel crop per edge")
    p.add_argument("--stride", type=int, default=4, help="pixel frames per VAE group")
    output = p.add_mutually_exclusive_group()
    output.add_argument(
        "--report",
        type=Path,
        help="new folder with an offline HTML review, ranked CSVs and JSON",
    )
    output.add_argument(
        "--out",
        type=Path,
        help="write a .csv table or a detailed JSON report (default JSON to stdout)",
    )
    p.add_argument("--plots", type=Path, help="directory for per-clip SVG timelines")
    p.add_argument(
        "--top", type=int, help="print the N largest boundary peaks per mode on stderr"
    )
    opts = p.parse_args(argv)
    if opts.top is not None and opts.top < 1:
        p.error("--top must be a positive integer")
    src = opts.video or opts.latents
    video = opts.video is not None
    try:
        if opts.report:
            if opts.report.exists() or opts.report.is_symlink():
                raise ValueError("choose a new report directory")
            if opts.runs and opts.runs.resolve() in opts.report.resolve().parents:
                raise ValueError("write reports outside the directory of runs")
            if opts.plots and (
                opts.plots.resolve() == opts.report.resolve()
                or opts.report.resolve() in opts.plots.resolve().parents
            ):
                raise ValueError("keep --plots separate from the new report directory")
        if opts.run or opts.runs:
            if (
                any(
                    x is not None
                    for x in (
                        opts.reference,
                        opts.chunk_size,
                        opts.boundaries,
                        opts.layout,
                        opts.profile,
                        opts.reference_key,
                    )
                )
                or opts.stride != 4
                or opts.key != "z"
            ):
                raise ValueError("run evaluation gets its reference and geometry from run.json")
            roots = [opts.run] if opts.run else _folders(opts.runs)
            if opts.out and opts.out.resolve() in {
                (root / name).resolve()
                for root in roots
                for name in (
                    "run.json",
                    "candidate.safetensors",
                    "standard.safetensors",
                    "candidate.mp4",
                    "standard.mp4",
                )
            }:
                raise ValueError("output would overwrite run data")
            if opts.runs and opts.plots and opts.runs.resolve() in opts.plots.resolve().parents:
                raise ValueError("write plots outside the directory of runs")
            output = (
                evaluate_run(opts.run, crop=opts.crop)
                if opts.run
                else evaluate_runs(opts.runs, crop=opts.crop)
            )
            if opts.plots:
                for name, row in output.get("clips", {"": output}).items():
                    dest = opts.plots / name
                    dest.mkdir(exist_ok=True, parents=True)
                    for kind in ("latent", "pixel"):
                        if kind in row:
                            write_svg(row[kind], dest / (kind + ".svg"))
            _emit(opts, output, (opts.run or opts.runs).resolve().name)
            return
        if opts.chunk_size is None and opts.boundaries is None and opts.profile is None:
            raise ValueError("choose --profile, --chunk-size or --boundaries")
        if opts.reference_key is not None and opts.reference is None:
            raise ValueError(
                "--reference-key requires --reference. For two keys in one file, "
                "pass the same file as both inputs."
            )
        if not src.exists():
            raise ValueError(f"missing input {src}")
        if opts.reference and (
            not opts.reference.exists() or src.is_dir() != opts.reference.is_dir()
        ):
            raise ValueError("reference must match file or directory input")
        suffixes = (
            {".npy", ".safetensors"} if not video else {".mp4", ".mov", ".webm", ".avi", ".mkv"}
        )
        paths = (
            sorted(q for q in src.iterdir() if q.is_file() and q.suffix.lower() in suffixes)
            if src.is_dir()
            else [src]
        )
        if not paths:
            raise ValueError("no supported inputs")
        spec = opts.boundaries
        if (
            spec
            and spec.endswith(".json")
            and opts.out
            and Path(spec).resolve() == opts.out.resolve()
        ):
            raise ValueError("output would overwrite boundary definitions")
        if spec:
            spec = (
                json.loads(Path(spec).read_text())
                if spec.endswith(".json")
                else [int(x) for x in spec.split(",")]
            )
            if not isinstance(spec, (list, dict)):
                raise ValueError("boundary JSON must be an array or a map keyed by filename")
        elif spec is not None:
            raise ValueError("empty boundaries")
        if opts.out and any(
            opts.out.resolve() == path.resolve()
            for path in paths
            + ([opts.reference] if opts.reference and opts.reference.is_file() else [])
        ):
            raise ValueError("output would overwrite an input")
        candidates = {p.name: p for p in paths}
        refs = None
        if opts.reference:
            if src.is_dir():
                refs = {
                    p.name: p
                    for p in opts.reference.iterdir()
                    if p.is_file() and p.suffix.lower() in suffixes
                }
                if opts.out and any(
                    path.resolve() == opts.out.resolve() for path in refs.values()
                ):
                    raise ValueError("output would overwrite an input")
            else:
                refs = {src.name: opts.reference}
        # A reference library or a boundary manifest can cover several subsets.
        if refs is not None:
            missing = sorted(candidates.keys() - refs.keys())
            if missing:
                raise ValueError(f"missing reference for {missing[:3]}")
            refs = {name: refs[name] for name in candidates}
        if isinstance(spec, dict):
            missing = sorted(candidates.keys() - spec.keys())
            if missing:
                raise ValueError(f"missing boundaries for {missing[:3]}")
            spec = {name: spec[name] for name in candidates}
        args = {"videos" if video else "latents": candidates}
        batch = evaluate_batch(
            **args,
            reference=refs,
            profile=opts.profile,
            chunk_size=opts.chunk_size,
            boundaries=spec,
            layout=opts.layout,
            key=opts.key,
            reference_key=opts.reference_key,
            crop=opts.crop,
            stride=opts.stride,
            frequency_bands=opts.bands,
        )
        rows = batch["clips"]
        result = batch if src.is_dir() else rows[src.name]
        if opts.plots:
            opts.plots.mkdir(exist_ok=True, parents=True)
            for name, row in rows.items():
                write_svg(row, opts.plots / (name + ".svg"))
        _emit(opts, result, src.name)
    except (ValueError, TypeError, ImportError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
