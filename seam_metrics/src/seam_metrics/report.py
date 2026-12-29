"""Tabular scores and dependency-free timelines."""

import csv
import json
from pathlib import Path


def write_svg(result, path):
    """Plot transition differences, including the two sides of each chunk boundary."""
    xmax = result["frames"] - 1
    curves = [("Candidate", result["changes"], "#165ca3")]
    if "reference_changes" in result:
        curves.insert(0, ("Standard", result["reference_changes"], "#7e8790"))
    top = max(max(y) for _, y, _ in curves)

    def x(t):
        return 78 + 774 * (t - 1) / (xmax - 1)

    def y(v):
        return 254 - 177 * v / top

    unit = "Latent" if result["mode"] == "latent" else "Pixel"
    score = f"R = {result['R']:.4f}"
    if "delta_R" in result:
        score += f"     ΔR = {result['delta_R']:+.4f}"
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 318" font-family="system-ui,sans-serif" font-size="13" fill="#192b38">',
        f"<title>{unit} temporal changes at chunk boundaries</title>",
        '<rect width="900" height="318" fill="#fff"/>',
        f'<text x="28" y="28" font-size="17" font-weight="600">{unit} mean absolute change</text>',
        f'<text x="858" y="28" text-anchor="end" font-size="16">{score}</text>',
    ]
    for i, (label, _, color) in enumerate(curves + [("Boundary", [], "#c85318")]):
        left = 30 + 125 * i
        body.append(f'<path d="M{left} 50h18" stroke="{color}" stroke-width="3"/>')
        body.append(f'<text x="{left + 25}" y="54">{label}</text>')
    for i in range(4):
        v = top * i / 3
        body.append(f'<path d="M78 {y(v)}h774" stroke="#dee4ec"/>')
        body.append(f'<text x="69" y="{y(v) + 4}" text-anchor="end">{v:.3g}</text>')
    for t in result["boundaries"]:
        body.append(f'<path d="M{x(t)} 74V254" stroke="#c85318" stroke-dasharray="4 4"/>')
    for _, values, color in curves:
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values, 1))
        body.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
    prev = -100
    for i, t in enumerate(result["boundaries"]):
        value = result["per_boundary"][i]
        body.append(
            f'<circle cx="{x(t)}" cy="{y(result["changes"][t - 1])}" r="4" fill="#c85318"><title>Frame {t}, R = {value:.4f}</title></circle>'
        )
        if x(t) > prev + 56:
            body.append(f'<text x="{x(t)}" y="275" text-anchor="middle">{t}</text>')
            prev = x(t)
    body.append(
        '<text x="465" y="302" text-anchor="middle">First frame of the next chunk (zero-based)</text></svg>'
    )
    Path(path).write_text("".join(body), encoding="utf-8")


def _literal(name):
    return "'" + name if name.lstrip().startswith(("=", "+", "-", "@")) else name


def _scores(result, clip):
    for name, record in result.get("clips", {clip: result}).items():
        scores = (
            [record]
            if "mode" in record
            else [record[key] for key in ("latent", "pixel") if key in record]
        )
        for score in scores:
            yield name, record, score


def write_csv(result, path, *, clip="sample"):
    """One row per clip and measurement domain, for any evaluate* result."""
    columns = [
        "clip",
        "mode",
        "frames",
        "R",
        "reference_R",
        "delta_R",
        "max_delta_frame",
        "max_delta_R",
        "boundary",
        "within",
    ]
    reference_fields = ("reference_boundary", "reference_within")
    bands = ("low", "mid", "high")
    measures = ("R", "reference_R", "delta_R")
    rows = []
    run_fields = (
        "model",
        "offset",
        "gpus",
        "first_chunk_exact",
        "standard_s",
        "candidate_s",
        "denoising_speedup",
        "standard_denoising_fps",
        "candidate_denoising_fps",
        "standard_peak_gib",
        "candidate_peak_gib",
        "standard_optimizations",
        "candidate_optimizations",
    )
    for name, record, score in _scores(result, clip):
        row = {key: score.get(key) for key in columns}
        row["clip"] = _literal(name)
        if "model" in record:
            row.update({key: record.get(key) for key in run_fields})
        if "delta_per_boundary" in score:
            row.update({key: score.get(key) for key in reference_fields})
            values = score["delta_per_boundary"]
            peak = values.index(max(values))
            row["max_delta_frame"] = score["boundaries"][peak]
            row["max_delta_R"] = values[peak]
        for band, values in score.get("bands", {}).items():
            for key in measures:
                row[f"{band}_{key}"] = values.get(key)
        rows.append(row)
    if any("model" in row for row in rows):
        columns.extend(run_fields)
    if any("low_R" in row for row in rows):
        columns.extend(f"{band}_{key}" for band in bands for key in measures)
    if any("reference_boundary" in row for row in rows):
        columns.extend(reference_fields)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rank_clips(result, *, by="peak", mode=None, clip="sample"):
    """Rank signed local or clip-level increases, keeping each domain separate."""
    if by not in ("peak", "mean") or mode not in (None, "latent", "pixel"):
        raise ValueError("choose by='peak' or 'mean' and optionally mode='latent' or 'pixel'")
    groups = {}
    for name, record, score in _scores(result, clip):
        if mode and score["mode"] != mode:
            continue
        paired = "delta_R" in score
        changes = score["delta_per_boundary" if paired else "per_boundary"]
        peak = max(changes)
        frame = score["boundaries"][changes.index(peak)]
        row = dict(
            clip=name,
            mode=score["mode"],
            metric="delta_R" if paired else "R",
            peak=peak,
            mean=score["delta_R" if paired else "R"],
            from_frame=frame - 1,
            to_frame=frame,
            first_chunk_exact=record.get("first_chunk_exact"),
        )
        groups.setdefault((row["mode"], row["metric"]), []).append(row)
    output = []
    for key in sorted(groups):
        rows = groups[key]
        for measure in ("peak", "mean"):
            rows.sort(key=lambda r: (-r[measure], r["clip"]))
            for i, row in enumerate(rows, 1):
                row[measure + "_rank"] = i
        output.extend(sorted(rows, key=lambda r: r[by + "_rank"]))
    return output


def _review(result, folder, clip):
    from importlib.resources import files

    ranked = rank_clips(result, clip=clip)
    with (folder / "ranking.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "mode",
            "metric",
            "peak_rank",
            "mean_rank",
            "clip",
            "peak",
            "mean",
            "from_frame",
            "to_frame",
            "first_chunk_exact",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(dict(row, clip=_literal(row["clip"])) for row in ranked)
    scores = {(name, s["mode"]): s for name, _, s in _scores(result, clip)}
    rows = [{**r, "score": scores[r["clip"], r["mode"]]} for r in ranked]
    # Never interpolate raw file names as markup, including script end tags.
    data = json.dumps(rows, allow_nan=False, ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    viewer = files("seam_metrics").joinpath("review.html").read_text(encoding="utf-8")
    (folder / "index.html").write_text(
        viewer.replace("__REPORT_DATA__", data), encoding="utf-8"
    )


def write_report(result, directory, *, clip="sample"):
    """Write clip scores, individual transitions and full JSON to a new directory."""
    folder = Path(directory)
    payload = json.dumps(result, allow_nan=False, indent=2)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "scores.json").write_text(payload + "\n", encoding="utf-8")
    write_csv(result, folder / "clips.csv", clip=clip)
    with (folder / "boundaries.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("clip", "mode", "from_frame", "to_frame", "R", "reference_R", "delta_R")
        )
        for name, _, score in _scores(result, clip):
            for i, frame in enumerate(score["boundaries"]):
                values = [
                    score[k][i] if k in score else None
                    for k in ("per_boundary", "reference_per_boundary", "delta_per_boundary")
                ]
                writer.writerow((_literal(name), score["mode"], frame - 1, frame, *values))
    _review(result, folder, clip)
    return folder
