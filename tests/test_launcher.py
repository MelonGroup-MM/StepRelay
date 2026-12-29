import json
import subprocess
from pathlib import Path

import pytest
import torch
from steprelay.cli import main

from steprelay import cli, generate


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)


@pytest.mark.parametrize("model,frames,block", [("wan", 81, 3), ("hunyuan", 77, 4)])
def test_plan_only(tmp_path, capsys, model, frames, block):
    dst = tmp_path / "absent"
    main(
        [
            model,
            "--base",
            "model",
            "--checkpoint",
            "student",
            "--image",
            "first.png",
            "--prompt",
            "sunrise",
            "--dry-run",
            "--gpus",
            "4",
            "--out",
            str(dst),
            "--compare",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert not dst.exists()
    assert manifest["paired"] and manifest["video"]
    assert manifest["decoded_frames"] == frames and manifest["chunk_size"] == block


def test_launcher_pairs_same_inputs(monkeypatch, tmp_path):
    monkeypatch.setenv("PET_NNODES", "6")
    monkeypatch.setenv("PET_NODE_RANK", "3")
    save = pytest.importorskip("safetensors.torch").save_file
    monkeypatch.setattr(cli, "_preflight", lambda *args: None)
    calls = []

    def execute(title, args):
        target = Path(args[args.index("--out") + 1])
        if args[0] == "torch.distributed.run":
            calls.append(args)
            save({"z": torch.ones(1, 20, 32, 30, 52, dtype=torch.bfloat16)}, target)
        else:
            target.write_bytes(b"test")

    monkeypatch.setattr(cli, "_execute", execute)
    dst = generate(
        "hunyuan",
        checkpoint="dmd",
        base="base",
        image="a.png",
        prompt="sun",
        gpus=4,
        compare=True,
        seed=13,
        out=tmp_path / "out",
    )
    assert {p.name for p in dst.iterdir()} == {
        "candidate.safetensors",
        "standard.safetensors",
        "candidate.mp4",
        "standard.mp4",
        "run.json",
    }
    for k in ("--seed", "--condition", "--checkpoint"):
        assert calls[0][calls[0].index(k) + 1] == calls[1][calls[1].index(k) + 1]
    assert [c[c.index("--offset") + 1] for c in calls] == [0, 3]
    assert "--nproc_per_node=4" in calls[0] and "--nproc_per_node=1" in calls[1]
    assert all("--nnodes=1" in c and "--node-rank=0" in c for c in calls)
    assert json.loads((dst / "run.json").read_text())["first_chunk"] == {
        "exact_match": True,
        "max_abs_diff": 0.0,
    }
    with pytest.raises(FileExistsError):
        generate("hunyuan", checkpoint="dmd", condition="in", latents_only=True, out=dst)


def test_preflight_checks_inputs_without_writing(tmp_path, monkeypatch, capsys):
    from steprelay import __version__

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(cli, "find_spec", lambda name: object())
    monkeypatch.setattr(cli, "_execute", lambda *args: pytest.fail("launched worker"))
    condition = tmp_path / "cond.safetensors"
    target = tmp_path / "new" / "out"
    args = [
        "hunyuan",
        "--preflight",
        "--checkpoint",
        str(tmp_path),
        "--out",
        str(target),
        "--condition",
        str(condition),
        "--latents-only",
    ]
    with pytest.raises(SystemExit):
        main(args)
    assert "condition must point" in capsys.readouterr().err
    condition.touch()
    main(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["preflight"] == "passed" and plan["steprelay_version"] == __version__
    assert not target.parent.exists()
    with pytest.raises(SystemExit):
        main([*args, "--dry-run"])


def test_first_chunk_diagnostic(tmp_path, capsys):
    save = pytest.importorskip("safetensors.torch").save_file
    x = torch.zeros(1, 6, 1, 1, 1, dtype=torch.bfloat16)
    save({"z": x}, tmp_path / "standard.safetensors")
    candidate = tmp_path / "candidate.safetensors"
    x[:, 3:] = 10
    save({"z": x}, candidate)
    assert cli._compare_first_chunk(tmp_path, 3)["exact_match"]
    assert not capsys.readouterr().err
    x[:, -1] = float("inf")
    save({"z": x}, candidate)
    with pytest.raises(ValueError, match="non-finite"):
        cli._check_output(candidate, tuple(x.shape))
    x[:, -1] = 10
    x[:, 2] = -0.5
    save({"z": x}, candidate)
    assert cli._compare_first_chunk(tmp_path, 3) == {
        "exact_match": False,
        "max_abs_diff": 0.5,
    }
    assert "First chunks differ" in capsys.readouterr().err
    x[:, 0] = float("nan")
    save({"z": x}, candidate)
    with pytest.raises(ValueError, match="non-finite"):
        cli._compare_first_chunk(tmp_path, 3)


@pytest.mark.parametrize("failure", ["missing", "error", "bad_shape"])
def test_incomplete_run_cleanup(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(cli, "_preflight", lambda *args: None)

    def execute(title, args):
        if failure == "error":
            raise subprocess.CalledProcessError(1, "worker")
        if failure == "bad_shape":
            save = pytest.importorskip("safetensors.torch").save_file
            save({"z": torch.ones(1, 1, 1, 1, 1)}, args[args.index("--out") + 1])

    monkeypatch.setattr(cli, "_execute", execute)
    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        generate(
            "wan",
            checkpoint="model.pt",
            config="config",
            condition="cond",
            latents_only=True,
            out=tmp_path / "run",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(gpus=5),
        dict(gpus=False),
        dict(seed=-1),
        dict(camera="w*19"),
        dict(prompt="sky"),
        dict(compare=True, offset=3),
        dict(compare="yes"),
        dict(config="other"),
    ],
)
def test_invalid_plan(tmp_path, kwargs):
    with pytest.raises(ValueError):
        generate(
            "hunyuan",
            checkpoint="dmd",
            condition="batch",
            latents_only=True,
            dry_run=True,
            out=tmp_path / "run",
            **kwargs,
        )


@pytest.mark.parametrize(
    "available,offset,workers,placement",
    [
        (1, 0, 1, [0, 0, 0, 0]),
        (2, 0, 2, [0, 0, 1, 1]),
        (3, 0, 3, [0, 0, 1, 2]),
        (4, 0, 4, [0, 1, 2, 3]),
        (8, 0, 4, [0, 1, 2, 3]),
        (8, 1, 3, [0, 0, 1, 2]),
        (8, 2, 2, [0, 0, 0, 1]),
        (8, 3, 1, [0, 0, 0, 0]),
    ],
)
def test_auto_plan(available, offset, workers, placement, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: available)
    main(["wan", "--dry-run", "--offset", str(offset)])
    result = json.loads(capsys.readouterr().out)
    assert result["gpus"] == workers
    assert result["step_to_rank"] == placement
    assert result["pipeline_overlap"] == (workers > 1)
    if available == 1:
        assert "No pipeline speedup" in " ".join(result["notes"])


def test_benchmark_run(tmp_path, monkeypatch):
    save = pytest.importorskip("safetensors.torch").save_file
    monkeypatch.setattr(cli, "_preflight", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)

    def execute(title, args):
        assert args[args.index("--warmup") + 1] == 1 and args[args.index("--repeats") + 1] == 3
        baseline = args[args.index("--offset") + 1] == 3
        assert f"--nproc_per_node={1 if baseline else 3}" in args
        Path(args[args.index("--timings") + 1]).write_text(
            json.dumps(
                dict(
                    median_s=3 if baseline else 2,
                    warmup=1,
                    samples_s=[1, 4, 3 if baseline else 2],
                )
            )
        )
        save({"z": torch.ones((1, 20, 32, 30, 52))}, args[args.index("--out") + 1])

    monkeypatch.setattr(cli, "_execute", execute)
    folder = generate(
        "hunyuan",
        condition="cond",
        checkpoint="dmd",
        latents_only=True,
        benchmark=True,
        out=tmp_path / "pair",
    )
    data = json.loads((folder / "run.json").read_text())
    assert data["gpus"] == 3 and data["paired"]
    assert data["denoising"]["speedup"] == 1.5
    assert not list(folder.glob("*.timing.json"))


def test_offline_preview(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    main(["hunyuan", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["visible_gpus"] == 0 and not plan["cuda_count_sufficient"]
    assert plan["gpus"] == 4 and "Plan only" in plan["notes"][0]


def test_no_speedup_hint(tmp_path, capsys):
    for name, sec in [("standard", 1), ("candidate", 2)]:
        (tmp_path / (name + ".timing.json")).write_text(json.dumps({"median_s": sec}))
    assert cli._benchmark_summary(tmp_path, {"exact_match": True})["speedup"] == 0.5
    assert "No measured speedup" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["wan", "hunyuan"])
def test_visible_devices_checked_before_assets(model, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    folder = tmp_path / "run"
    with pytest.raises(ValueError, match="need 2 visible CUDA devices, found 1"):
        generate(
            model, checkpoint="absent", condition="cond", latents_only=True, gpus=2, out=folder
        )
    assert not folder.exists()


def test_wan_preflight_resolves_upstream_config(tmp_path, monkeypatch):
    config = tmp_path / "wan.yaml"
    config.touch()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(cli, "find_spec", lambda name: object())
    monkeypatch.setattr(cli, "_wan_config", lambda: config)
    checkpoint, cond = tmp_path / "model.pt", tmp_path / "cond.safetensors"
    checkpoint.touch()
    cond.touch()
    found = cli._preflight("wan", None, checkpoint, None, cond, None, None, 3, True)
    assert found == config
