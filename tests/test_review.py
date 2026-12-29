import csv
import json

import numpy as np
import pytest
from seam_metrics.cli import main

from seam_metrics import evaluate, evaluate_batch, evaluate_changes, rank_clips, write_report


@pytest.mark.parametrize(
    "profile,length,block", [("wan", 21, 3), ("hunyuan", 20, 4), ("h3", 22, 5)]
)
def test_injected_seams_and_replay(profile, length, block):
    x = np.arange(length, dtype="f").reshape(1, length, 1, 1, 1)
    for frame in range(block, length, block):
        y = x.copy()
        y[:, frame:] += 4
        scored = evaluate(y, reference=x, profile=profile, layout="BTCHW")
        replay = evaluate_changes(
            scored["changes"],
            boundaries=scored["boundaries"],
            reference_changes=scored["reference_changes"],
        )
        assert scored == replay
        (peak,) = rank_clips(replay)
        assert peak["to_frame"] == frame and peak["peak"] == 4
        assert peak["mean"] == pytest.approx(4 / len(scored["boundaries"]))
        inner = x.copy()
        inner[:, frame - 1 :] += 4
        assert evaluate(inner, reference=x, chunk_size=block)["delta_R"] < 0
        assert evaluate(x * 3, reference=x, chunk_size=block)["delta_R"] == 0


def test_pixel_replay_and_batch():
    x = np.arange(22, dtype="f").reshape(1, 22, 1, 1, 1)
    ref = np.concatenate([x, x], axis=0)
    y = ref.copy()
    y[0, 9:] += 2
    group = evaluate_batch(videos=y, reference=ref, boundaries=[9], crop=0)
    first = group["clips"]["0"]
    assert first == evaluate_changes(
        first["changes"],
        mode="pixel",
        boundaries=[9],
        crop=0,
        reference_changes=first["reference_changes"],
    )
    assert rank_clips(group)[0]["peak"] == 2
    assert rank_clips(group)[1]["peak"] == 0
    assert group["summary"]["mean_delta_R"] == 1
    assert group["summary"]["mean_reference_R"] == 1
    assert group["summary"]["mean_R"] == 2


@pytest.mark.parametrize("missing", ["first", "last"])
def test_missing_reference_in_paired_batch(missing):
    a = np.arange(21, dtype="f").reshape(21, 1, 1, 1)
    clips = {"first": a, "last": a}
    with pytest.raises(ValueError, match=f"{missing}: missing reference"):
        evaluate_batch(clips, reference={**clips, missing: None}, profile="wan")


def test_mapping_and_batch_do_not_average_clips():
    a = np.arange(21, dtype="f").reshape(21, 1, 1, 1)
    b = a.copy()
    b[3:] += 4
    c = a.copy()
    for frame in range(3, 21, 3):
        c[frame:] += 1
    data = evaluate_batch(
        {"local": b, "broad": c}, reference={"broad": a, "local": a}, profile="wan"
    )
    assert rank_clips(data)[0]["clip"] == "local"
    assert rank_clips(data, by="mean")[0]["clip"] == "broad"
    assert not rank_clips(data, mode="pixel")
    with pytest.raises(ValueError, match="unmatched"):
        evaluate_batch({"clip": b}, reference={"other": a}, profile="wan")
    with pytest.raises(ValueError, match="layout"):
        evaluate_batch(b[None], layout="TCHW", profile="wan")
    with pytest.raises(ValueError, match="boundary map"):
        evaluate_batch({"clip": b}, boundaries={"other": [3, 6]})
    with pytest.raises(ValueError, match="bad"):
        evaluate_batch({"bad": b[:2]}, chunk_size=3)


def test_signed_ranking_and_escaping(tmp_path):
    item = evaluate_changes(
        [1, 4, 1, 1, 1], boundaries=[2, 4], reference_changes=[1, 8, 1, 3, 1]
    )
    assert rank_clips(item)[0]["peak"] == -2
    bad = "=x</script><script>alert(1)</script>"
    result = {"clips": {bad: item, "a": item}}
    folder = write_report(result, tmp_path / "review")
    text = (folder / "index.html").read_text()
    assert bad not in text and "__REPORT_DATA__" not in text
    js = json.loads(text.split('id="data">')[1].split("</script>")[0])
    assert js[0]["clip"] == bad and js[0]["peak_rank"] == 1
    with (folder / "ranking.csv").open(encoding="utf-8-sig") as f:
        ranked = list(csv.DictReader(f))
    assert ranked[0]["clip"] == "'" + bad
    assert ranked[0]["to_frame"] == "4"
    assert rank_clips(evaluate_changes([1, 3, 1], boundaries=[2]))[0]["metric"] == "R"


def test_cli_top_keeps_json(tmp_path, capsys):
    np.save(tmp_path / "a.npy", np.arange(12, dtype=float).reshape(12, 1, 1))
    main(["--latents", str(tmp_path), "--chunk-size", "3", "--top", "1"])
    cap = capsys.readouterr()
    assert "latent #1 'a.npy'" in cap.err
    assert json.loads(cap.out)["summary"]["clips"] == 1
    with pytest.raises(SystemExit):
        main(["--latents", str(tmp_path), "--chunk-size", "3", "--top", "0"])


@pytest.mark.parametrize("changes", [[1, -1, 2], [float("nan"), 2, 3], [1], [[1], [2]]])
def test_invalid_trace(changes):
    with pytest.raises(ValueError):
        evaluate_changes(changes, boundaries=[1])


def test_score_a_subset_of_a_reference_directory(tmp_path, capsys):
    target, ref = tmp_path / "sample", tmp_path / "all"
    target.mkdir()
    ref.mkdir()
    a = np.arange(12, dtype=float).reshape(12, 1, 1)
    for path in (target / "a.npy", ref / "a.npy", ref / "b.npy"):
        np.save(path, a)
    manifest = tmp_path / "bounds.json"
    manifest.write_text(json.dumps({"a.npy": [3, 6, 9], "b.npy": [3]}))
    args = ["--latents", str(target), "--reference", str(ref), "--boundaries", str(manifest)]
    main(args)
    batch = json.loads(capsys.readouterr().out)
    assert list(batch["clips"]) == ["a.npy"]
    assert batch["summary"]["mean_delta_R"] == 0
    (ref / "a.npy").unlink()
    with pytest.raises(SystemExit):
        main(args)
    assert "a.npy" in capsys.readouterr().err
