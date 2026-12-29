import json

import numpy as np
import pytest
from seam_metrics.cli import main

from seam_metrics import evaluate, evaluate_run


@pytest.mark.parametrize(
    "profile,n,block,starts",
    [
        ("wan", 21, 3, [9, 21, 33, 45, 57, 69]),
        ("hunyuan", 20, 4, [13, 29, 45, 61]),
    ],
)
def test_profile(tmp_path, profile, n, block, starts):
    rng = np.random.default_rng(10)
    z = rng.normal(size=(n, 2, 10, 10))
    video = rng.normal(size=(4 * n - 3, 10, 10, 3))
    assert evaluate(z, profile=profile) == evaluate(z, chunk_size=block)
    assert evaluate(video=video, profile=profile, crop=0)["boundaries"] == starts
    with pytest.raises(ValueError, match="profile requires"):
        evaluate(video=video[:-1], profile=profile, crop=0)
    with pytest.raises(ValueError, match="profile fixes"):
        evaluate(z, profile=profile, chunk_size=block)
    np.save(tmp_path / "z.npy", z)
    main(
        [
            "--latents",
            str(tmp_path / "z.npy"),
            "--profile",
            profile,
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert json.loads((tmp_path / "out.json").read_text())["frames"] == n


@pytest.fixture
def run(tmp_path):
    save = pytest.importorskip("safetensors.numpy").save_file
    rng = np.random.default_rng(5)
    manifest = dict(
        schema="steprelay.run.v1",
        model="hunyuan",
        offset=0,
        seed=1234,
        gpus=4,
        paired=True,
        video=False,
        layout="BTCHW",
        latent_frames=20,
        chunk_size=4,
        decoded_frames=77,
        vae_stride=4,
    )
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    for name in ["candidate", "standard"]:
        save(
            {"z": rng.normal(size=(1, 20, 2, 16, 16)).astype("f")},
            tmp_path / (name + ".safetensors"),
        )
    return tmp_path


def change(run, **items):
    path = run / "run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **items}))


def test_scoring_run(run):
    one = evaluate_run(run)
    assert set(one) == {"model", "paired", "offset", "gpus", "latent"}
    assert one["gpus"] == 4
    m = one["latent"]
    assert len(m["delta_per_boundary"]) == 4
    assert np.mean(m["delta_per_boundary"]) == pytest.approx(m["delta_R"])
    assert set(m["bands"]) == {"low", "mid", "high"}
    main(["--run", str(run), "--plots", str(run / "plots"), "--out", str(run / "scores.json")])
    assert json.loads((run / "scores.json").read_text()) == one
    assert (run / "plots/latent.svg").is_file()
    change(run, paired=False)
    assert "delta_R" not in evaluate_run(run)["latent"]


def test_invalid_pair_and_cli(run):
    with pytest.raises(SystemExit):
        main(["--run", str(run), "--profile", "hunyuan"])
    with pytest.raises(SystemExit):
        main(["--run", str(run), "--out", str(run / "run.json")])
    std = run / "standard.safetensors"
    std.unlink()
    with pytest.raises(ValueError, match="missing"):
        evaluate_run(run)
    std.symlink_to(run / "candidate.safetensors")
    with pytest.raises(ValueError, match="linked"):
        evaluate_run(run)


@pytest.mark.parametrize(
    "bad",
    [
        {"schema": "other"},
        {"model": "other"},
        {"chunk_size": 2},
        {"paired": 1},
        {"video": True},
    ],
)
def test_invalid_manifest(run, bad):
    change(run, **bad)
    with pytest.raises(ValueError):
        evaluate_run(run)


def test_matched_runs(run, capsys):
    from seam_metrics import evaluate_runs

    parent = run / "experiments"
    parent.mkdir()
    for name in ("a", "b"):
        case = parent / name
        case.mkdir()
        for file in run.iterdir():
            if file.is_file():
                (case / file.name).write_bytes(file.read_bytes())
    out = evaluate_runs(parent)
    one = out["clips"]["a"]["latent"]["delta_R"]
    summary = out["summary"]["latent"]
    assert summary["clips"] == 2 and summary["mean_delta_R"] == pytest.approx(one)
    assert summary["paired_clip_ci95"] == pytest.approx([one, one])
    main(
        [
            "--runs",
            str(parent),
            "--plots",
            str(run / "figs"),
            "--out",
            str(run / "report/scores.json"),
        ]
    )
    assert (run / "figs/b/latent.svg").is_file()
    stderr = capsys.readouterr().err
    assert "mean_delta_R" in stderr and "mean_reference_R" in stderr
    change(parent / "b", offset=1)
    with pytest.raises(ValueError, match="consistent"):
        evaluate_runs(parent)


def test_h3_latent_profile(tmp_path, capsys):
    rng = np.random.default_rng(42)
    z = rng.normal(size=(1, 24, 22, 4, 4)).astype("f")
    ref = z.copy()
    z[:, :, 20:] += 4.0
    fixed = evaluate(z, reference=ref, profile="h3")
    assert fixed == evaluate(z, reference=ref, layout="BCTHW", chunk_size=5)
    assert fixed["boundaries"] == [5, 10, 15, 20]
    assert fixed["delta_R"] > 0
    assert fixed["delta_per_boundary"].index(max(fixed["delta_per_boundary"])) == 3
    path = tmp_path / "sample.npy"
    np.save(path, z)
    main(["--latents", str(path), "--profile", "h3"])
    assert json.loads(capsys.readouterr().out) == evaluate(z, profile="h3")
    with pytest.raises(ValueError, match="latent-only"):
        evaluate(video=z, profile="h3")
    with pytest.raises(ValueError, match="requires 22"):
        evaluate(z[:, :, :-1], profile="h3")


def test_h3_cannot_use_fixed_stride_run_manifest(run):
    change(run, model="h3", latent_frames=22, chunk_size=5, decoded_frames=85)
    with pytest.raises(ValueError, match="unsupported run model"):
        evaluate_run(run)


def test_run_csv(run):
    import csv

    out = run / "report.csv"
    main(["--run", str(run), "--out", str(out)])
    with out.open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert row["clip"] == run.name
    assert row["mode"] == "latent"
    assert float(row["delta_R"]) == evaluate_run(run)["latent"]["delta_R"]


def test_report_with_per_gpu_times_and_boundary_rows(run, capsys):
    import csv
    import shutil

    parent = run / "runs"
    parent.mkdir()
    for count, speed in [(2, 1.01), (3, 1.27)]:
        folder = parent / f"take{count}"
        folder.mkdir()
        for f in run.iterdir():
            if f.is_file():
                shutil.copyfile(f, folder / f.name)
        change(
            folder,
            gpus=count,
            first_chunk={"exact_match": True},
            denoising={
                "speedup": speed,
                "standard": {"median_s": 2 * speed},
                "candidate": {"median_s": 2, "peak_allocated_bytes": 3 * 2**30},
            },
        )
    target = run / "summary"
    main(["--runs", str(parent), "--report", str(target)])
    assert "3 GPUs, median denoising speedup 1.27x" in capsys.readouterr().err
    report = json.loads((target / "scores.json").read_text())
    assert report["summary"]["timing_by_gpus"] == {
        "2": {"clips": 1, "median_speedup": 1.01},
        "3": {"clips": 1, "median_speedup": 1.27},
    }
    with (target / "clips.csv").open(encoding="utf-8-sig") as f:
        clips = list(csv.DictReader(f))
    with (target / "boundaries.csv").open(encoding="utf-8-sig") as f:
        bounds = list(csv.DictReader(f))
    assert len(clips) == 2 and len(bounds) == 8
    assert clips[0]["gpus"] == "2" and float(clips[1]["denoising_speedup"]) == 1.27
    assert clips[0]["first_chunk_exact"] == "True"
    assert float(clips[0]["standard_s"]) == 2.02
    assert float(clips[1]["candidate_s"]) == 2
    assert float(clips[1]["candidate_denoising_fps"]) == 77 / 2
    assert float(clips[1]["candidate_peak_gib"]) == 3
    assert clips[1]["standard_peak_gib"] == ""
    assert bounds[0]["from_frame"] == "3" and bounds[0]["to_frame"] == "4"
    for row in clips:
        deltas = [float(r["delta_R"]) for r in bounds if r["clip"] == row["clip"]]
        assert np.mean(deltas) == pytest.approx(float(row["delta_R"]))
    for bad in (target, parent / "bad"):
        with pytest.raises(SystemExit):
            main(["--runs", str(parent), "--report", str(bad)])


@pytest.mark.parametrize(
    "bad",
    [
        {"gpus": False},
        {"first_chunk": {}},
        {"first_chunk": {"exact_match": 1}},
        {"denoising": {"speedup": -1}},
        {"denoising": {"speedup": 1, "candidate": {"median_s": 1}}},
        {
            "denoising": {
                "speedup": 2,
                "candidate": {"median_s": 1},
                "standard": {"median_s": 1},
            }
        },
        {"denoising": {"speedup": "invalid"}},
        {
            "denoising": {
                "speedup": 1,
                "candidate": {"median_s": 1, "peak_allocated_bytes": -1},
                "standard": {"median_s": 1},
            }
        },
    ],
)
def test_invalid_run_metadata(run, bad):
    change(run, **bad)
    with pytest.raises(ValueError):
        evaluate_run(run)


def test_pairing_warning_does_not_corrupt_json(run, capsys):
    change(run, first_chunk={"exact_match": False})
    main(["--run", str(run)])
    captured = capsys.readouterr()
    assert json.loads(captured.out)["first_chunk_exact"] is False
    assert "first chunks differ" in captured.err


@pytest.mark.parametrize(
    "candidate,reason",
    [
        ({"samples_s": []}, "denoising samples"),
        ({"samples_s": [True]}, "denoising samples"),
        ({"samples_s": [0, 1, 2]}, "denoising samples"),
        ({"samples_s": [1, 2, 3]}, "median disagrees"),
        ({"warmup": -1}, "warmup"),
        ({"warmup": 2}, "disagree on warmup"),
        ({"device": "GPU B"}, "disagree on device"),
        ({"samples_s": [1, 1]}, "disagree on repeats"),
    ],
)
def test_mismatched_benchmark_protocol(run, candidate, reason):
    base = dict(median_s=1, warmup=1, samples_s=[1], device="GPU A")
    change(run, denoising=dict(speedup=1, standard=base, candidate={**base, **candidate}))
    with pytest.raises(ValueError, match=reason):
        evaluate_run(run)


def test_only_pool_matching_timing_protocols(run):
    import shutil

    from seam_metrics import evaluate_runs

    parent = run / "protocols"
    for name in ("a", "b"):
        folder = parent / name
        folder.mkdir(parents=True)
        for f in run.iterdir():
            if f.is_file():
                shutil.copyfile(f, folder / f.name)
        arm = dict(median_s=1, samples_s=[0.8, 1.2], device=name, warmup=1)
        change(folder, denoising=dict(speedup=1, standard=arm, candidate=arm))
    with pytest.raises(ValueError, match="b: inconsistent timing protocol"):
        evaluate_runs(parent)
    change(parent / "b", gpus=2)
    result = evaluate_runs(parent)
    assert result["clips"]["a"]["timing_protocol"] == dict(device="a", warmup=1, repeats=2)
    assert set(result["summary"]["timing_by_gpus"]) == {"2", "4"}


def test_report_separates_different_reference_optimizations(run):
    import shutil

    from seam_metrics import evaluate_runs

    parent = run / "modes"
    for mode in ("off", "torch"):
        folder = parent / mode
        folder.mkdir(parents=True)
        for f in run.iterdir():
            if f.is_file():
                shutil.copyfile(f, folder / f.name)
        change(
            folder,
            denoising={
                "speedup": 2.0,
                "candidate": {"median_s": 1.0, "optimizations": "torch"},
                "standard": {"median_s": 2.0, "optimizations": mode},
            },
        )
        result = evaluate_run(folder)
        assert result["standard_optimizations"] == mode
        assert result["candidate_optimizations"] == "torch"
    with pytest.raises(ValueError, match="optimization modes"):
        evaluate_runs(parent)
