import json
from xml.etree import ElementTree

import numpy as np
import pytest
from seam_metrics.cli import main

from seam_metrics import decoded_boundaries, evaluate, excess_seam_ratio, seam_ratio, write_svg


def ramp():
    return np.array([0, 1, 2, 5, 6, 7, 10, 11, 12], dtype=float)[:, None, None]


def test_latent_and_reference():
    x = ramp()
    y = np.arange(9)[:, None, None]
    assert seam_ratio(x, chunk_size=3) == 3
    assert excess_seam_ratio(x, y, boundaries=[3, 6]) == 2
    assert evaluate(x[None, None], layout="BCTHW", chunk_size=3)["R"] == 3
    assert "delta_R" not in evaluate(x, chunk_size=3)
    assert decoded_boundaries(21, 3) == [9, 21, 33, 45, 57, 69]
    assert decoded_boundaries(20, 4) == [13, 29, 45, 61]


def test_missing_reference_is_not_an_unpaired_score(tmp_path, capsys):
    with pytest.raises(ValueError, match="requires a reference"):
        evaluate(ramp(), chunk_size=3, reference_key="base")
    with pytest.raises(ValueError, match="requires a reference"):
        excess_seam_ratio(ramp(), None, chunk_size=3)
    path = tmp_path / "x.npy"
    np.save(path, ramp())
    with pytest.raises(SystemExit):
        main(["--latents", str(path), "--chunk-size", "3", "--reference-key", "base"])
    captured = capsys.readouterr()
    assert "--reference-key requires --reference" in captured.err
    assert captured.out == ""


def test_modalities_and_bands(tmp_path):
    a = np.random.default_rng(1).normal(size=(9, 2, 32, 32)).astype("f")
    result = evaluate(a, reference=a, chunk_size=3, frequency_bands=True)
    assert result["delta_R"] == 0
    power = abs(np.fft.fft2(np.diff(a, axis=0))) ** 2
    f = np.fft.fftfreq(32)
    r = np.hypot(f[:, None], f[None])
    levels = np.sqrt((power * ((r >= 0.08) & (r < 0.2))).sum(axis=(1, 2, 3)))
    assert result["bands"]["mid"]["R"] == pytest.approx(
        levels[[2, 5]].mean() / np.delete(levels, [2, 5]).mean()
    )
    assert evaluate(ramp(), chunk_size=3, frequency_bands=True)["bands"]["high"]["R"] is None
    write_svg(result, tmp_path / "plot.svg")
    assert ElementTree.parse(tmp_path / "plot.svg").getroot().tag.endswith("svg")


def test_pixel_local_normalization_and_crop():
    d = np.ones(24)
    d[4:7] = [1, 6, 3]
    d[15:18] = [3, 5, 7]
    y = np.cumsum(np.r_[0, d]).astype("uint8")
    x = np.tile(y[:, None, None, None], (1, 28, 28, 3))
    x[:, :, 0, 0] = 255 - y[:, None]
    res = evaluate(video=x, stride=1, boundaries=[6, 17])
    assert res["per_boundary"] == [3, 1]
    assert res["R"] == 2
    assert evaluate(video=x, reference=x, stride=1, boundaries=[6, 17])["delta_R"] == 0


def test_video_stream(tmp_path):
    av = pytest.importorskip("av")
    p = tmp_path / "file.mp4"
    with av.open(str(p), "w") as container:
        s = container.add_stream("libx264", rate=16)
        s.codec_context.width = s.codec_context.height = 32
        s.codec_context.pix_fmt = "yuv420p"
        for i in range(21):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), i * 7, dtype=np.uint8), format="rgb24"
            )
            for packet in s.encode(frame):
                container.mux(packet)
        for packet in s.encode():
            container.mux(packet)
    res = evaluate(video=p, reference=p, boundaries=[9])
    assert res["frames"] == 21 and res["delta_R"] == 0


@pytest.mark.parametrize(
    "bounds", [[0], [9], [3, 2], [2, 2], [], [1, 2, 3, 4, 5, 6, 7, 8], [1.5]]
)
def test_bad_bounds(bounds):
    with pytest.raises(ValueError):
        evaluate(ramp(), boundaries=bounds)


def test_bad_reference_and_no_motion():
    with pytest.raises(ValueError, match="matching"):
        evaluate(ramp(), reference=ramp()[:-1], chunk_size=3)
    with pytest.raises(ValueError, match="zero"):
        evaluate(np.zeros_like(ramp()), chunk_size=3)
    with pytest.raises(ValueError, match="finite"):
        evaluate(ramp() * np.nan, chunk_size=3)


def test_batch(tmp_path):
    d = tmp_path / "samples"
    d.mkdir()
    for i in range(2):
        np.save(d / f"{i}.npy", ramp())
    target = tmp_path / "results.json"
    main(
        [
            "--latents",
            str(d),
            "--reference",
            str(d),
            "--chunk-size",
            "3",
            "--out",
            str(target),
            "--bands",
        ]
    )
    data = json.loads(target.read_text())
    assert data["summary"]["clips"] == 2 and data["summary"]["paired_clip_ci95"] == [0, 0]
    assert data["summary"]["bands"]["high"]["R"]["n"] == 0


def test_csv_batch_and_peak(tmp_path):
    import csv

    clips = tmp_path / "clips"
    refs = tmp_path / "refs"
    clips.mkdir()
    refs.mkdir()
    output = tmp_path / "metrics.csv"
    standard = np.arange(21, dtype="f").reshape(21, 1, 1, 1)
    for name, jump in [("clip.npy", 3), ("=name.npy", 0)]:
        z = standard.copy()
        z[12:] += jump
        np.save(clips / name, z)
        np.save(refs / name, standard)
    main(
        [
            "--latents",
            str(clips),
            "--reference",
            str(refs),
            "--profile",
            "wan",
            "--bands",
            "--out",
            str(output),
        ]
    )
    with output.open(encoding="utf-8-sig") as f:
        results = {r["clip"]: r for r in csv.DictReader(f)}
    assert set(results) == {"clip.npy", "'=name.npy"}
    row = results["clip.npy"]
    assert row["mode"] == "latent" and row["max_delta_frame"] == "12"
    assert float(row["max_delta_R"]) == 3 and float(row["delta_R"]) == 0.5
    assert float(row["boundary"]) == 1.5 and float(row["reference_boundary"]) == 1
    assert float(row["within"]) == float(row["reference_within"]) == 1
    assert float(row["low_delta_R"]) == 0.5 and row["high_R"] == ""


def test_no_reference_csv_has_blank_comparison(tmp_path):
    import csv

    from seam_metrics import write_csv

    path = tmp_path / "scores.csv"
    write_csv(evaluate(ramp(), chunk_size=3), path)
    with path.open(encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert float(row["R"]) == 3
    assert row["delta_R"] == row["max_delta_frame"] == ""


def test_cli_names_bad_clip_and_protects_boundaries(tmp_path, capsys):
    pytest.importorskip("safetensors")
    (tmp_path / "bad.safetensors").write_bytes(b"invalid")
    spec = tmp_path / "bounds.json"
    spec.write_text("[3,6]")
    args = ["--latents", str(tmp_path), "--boundaries", str(spec)]
    with pytest.raises(SystemExit):
        main(args + ["--out", str(spec)])
    assert "overwrite boundary definitions" in capsys.readouterr().err
    assert spec.read_text() == "[3,6]"
    with pytest.raises(SystemExit):
        main(args)
    assert "bad.safetensors" in capsys.readouterr().err


def test_raw_report_without_reference(tmp_path):
    import csv

    source = tmp_path / "z.npy"
    np.save(source, ramp())
    report = tmp_path / "qc"
    main(["--latents", str(source), "--chunk-size", "3", "--report", str(report)])
    with (report / "boundaries.csv").open(encoding="utf-8-sig") as f:
        a, b = csv.DictReader(f)
    assert a["clip"] == "z.npy" and a["reference_R"] == a["delta_R"] == ""
    assert b["to_frame"] == "6" and float(b["R"]) == 3
