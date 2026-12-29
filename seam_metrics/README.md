# seam-metrics

Score temporal transitions at video chunk boundaries. The base install requires only NumPy. From this directory, use `python -m pip install .` for arrays, or `python -m pip install '.[video,tensors]'` to add PyAV and safetensors. The command `seam-eval` and `python -m seam_metrics` are equivalent.

Run `seam-eval --version` to record the evaluator version alongside your scores.

## Output formats

- `--out results.csv` writes one row per clip and domain (latent or pixel). `R`, `reference_R` and `delta_R` are clip scores. `max_delta_frame` marks the first frame of the boundary with the largest signed increase, and `max_delta_R` gives that local difference. A negative maximum means all boundary differences were negative. Optional band scores appear in separate columns. Missing and undefined scores are blank.
- `--out results.json` includes all boundaries, raw transition differences, and aggregate results for batches. Omit `--out` to send JSON to stdout. Add `--plots timelines` for per-clip SVG plots.
- In Python, `write_csv(result, "results.csv")` accepts the result of `evaluate`, `evaluate_batch`, `evaluate_changes`, `evaluate_run` or `evaluate_runs`. Import it from `seam_metrics`.

Paired summaries give `mean_R`, `mean_reference_R` and `mean_delta_R`, with equal weight per clip. In the CSV or JSON, compare `boundary` and `within` to `reference_boundary` and `reference_within`. A lower ratio can result from more motion inside chunks even if boundary changes stay the same.

## Score a StepRelay run

Use `--run` for output directories with the `steprelay.run.v1` schema. For older directories, use the file-based commands below with the matching profile and reference.

```sh
seam-eval --run runs/clip01 --plots plots --out scores.json
seam-eval --runs runs --report experiment --top 8
```

`--run` reads the `run.json` geometry and scores `candidate.safetensors` plus the MP4 if available. It uses `standard` files when the manifest indicates a pair. The result keeps `latent` (including three bands) and `pixel` scores separate. With `--out` or `--report`, a short summary goes to stderr. The default output is JSON on stdout. The frame reported with `max_delta` is the index of the largest signed increase in R, in the relevant latent or decoded frame coordinates.

Use `--report NEW_DIR` on any input to export an offline report. Add `--top N` to print the first N clips by signed peak per mode to stderr. All scores remain in the output. In Python, call `from seam_metrics import write_report` and `write_report(result, "experiment")`. Choose a new directory outside the runs folder and keep optional plots separate.

| File | Use |
| --- | --- |
| `index.html` | Search clips, compare transition curves and select boundaries offline. No media files are required. |
| `ranking.csv` | Find both peak and mean ranks, and the transition with the largest signed value. |
| `clips.csv` | Compare scores by clip and mode. Runs may also include the GPU count, first-chunk check, median denoising times (`standard_s` and `candidate_s`) and speedup. Timed runs include denoising frames per second and, when recorded, peak allocated memory in GiB per schedule. |
| `boundaries.csv` | Sort by `delta_R` to find the largest local increases. Frame indices are zero-based within each mode. |
| `scores.json` | Inspect all scores, batch summaries and timing by GPU count when present. |

`--runs` treats every direct non-hidden subdirectory as one run. Use a dedicated parent and keep plots and other output folders outside it. The model, offset, reference availability and video settings must agree. The caller is responsible for matching checkpoint and input protocols. Inspect `summary.latent` and `summary.pixel` separately. Use independent inputs when interpreting the bootstrap interval. Repeated runs of one input at different GPU counts are a timing check. They contribute repeated quality scores.

Keep different optimization pairs in separate parent folders. Within each GPU count, timed runs must agree on the recorded device, PyTorch and CUDA versions, warmup count and repeat count. The evaluator checks medians against raw samples when available. Each run's JSON includes the recorded settings under `timing_protocol`. A first-chunk mismatch prints a warning on stderr even when piping JSON to another program.

```python
from seam_metrics import evaluate_run, evaluate_runs

clip = evaluate_run("runs/clip01")
print(clip["latent"]["R"])
experiment = evaluate_runs("runs")
print(experiment["summary"]["latent"]["mean_R"])
```

## Score any method

```sh
seam-eval --video generated.mp4 --reference standard.mp4 --profile wan --out pixel.json
seam-eval --latents generated.safetensors --profile hunyuan --bands --out latent.json
```

Each profile targets one specific chunk layout. A different length raises an error. Supply explicit boundaries or a latent chunk size for any other layout, even if the frame count matches.

| Profile | Latent frames | Latent chunk size | Decoded frames | First frames of new chunks |
| --- | --- | --- | --- | --- |
| `wan` | 21 | 3 | 81 | 9, 21, 33, 45, 57, 69 |
| `hunyuan` | 20 | 4 | 77 | 13, 29, 45, 61 |
| `h3` | 22 | 5 | Latents only | 5, 10, 15, 20 (latent indices) |

`--profile h3` expects the **22-frame evaluation prefix** of SolarWM-H3 in BCTHW layout. The last chunk contains two frames. For example, run `seam-eval --latents candidate.safetensors --reference standard.safetensors --profile h3 --bands`. Use `--layout BTCHW` if you have transposed both files. A full 25-frame rollout requires either selecting its prefix first or using `--chunk-size 5 --layout BCTHW` for a separate full-length measurement. Supply verified decoded boundaries for H3 video. Its decoder does not follow the fixed stride used by the Wan and Hunyuan profiles.

In Python, use `evaluate(video="sample.mp4", profile="wan")`. Add a matched `reference` to obtain `delta_R`. The lists `per_boundary`, `reference_per_boundary` and `delta_per_boundary` follow the order of `boundaries`. The mean of the signed per-boundary differences is ΔR.

## Latent protocol

```python
import numpy as np
from seam_metrics import evaluate, write_svg

z = np.arange(9, dtype=np.float32)[:, None, None]
candidate = z.copy()
candidate[3:] += 2
candidate[6:] += 2
scores = evaluate(candidate, reference=z, chunk_size=3)
assert scores["R"] == 3 and scores["delta_R"] == 2
write_svg(scores, "changes.svg")
```

Use a single clip in TCHW, BTCHW with B=1, or THW. Set `layout="BCTHW"` for channel-first video. You can supply NumPy arrays, torch tensors, .npy paths, or .safetensors paths (default key `z`). For irregular chunks, use `boundaries=[3, 6]` instead of `chunk_size=3`. A partial final chunk is allowed for evaluation.

R is the mean absolute change across chunk boundaries divided by the mean absolute change over all other transitions. ΔR subtracts the matched standard clip's R. Frame changes use the mean over all channels and spatial positions, which cancels the common element count in the ratio.

```sh
seam-eval --latents generated.safetensors --reference standard.safetensors --chunk-size 3 --bands --out scores.json
seam-eval --latents h3.npy --layout BCTHW --chunk-size 5
```

For a paired file containing two keys, give the same path to both arguments and specify `--key` and `--reference-key`.

**Frequency bands.** `frequency_bands=True` or `--bands` applies spatial Fourier masks to each transition, with radial cutoffs 0.08 and 0.2 cycles per latent pixel. Each band uses the L2 norm over channels and masked Fourier coefficients, averaged separately within and across chunks. Zero interior energy makes a band undefined and yields JSON `null`. A zero denominator for the overall score raises a clear error.

## Pixel protocol

```python
from seam_metrics import decoded_boundaries, evaluate

boundaries = decoded_boundaries(20, 4, stride=4)  # [13, 29, 45, 61]
scores = evaluate(video="sample.mp4", reference="standard.mp4", boundaries=boundaries)
```

Boundary b compares zero-based frames b−1 and b. Each index identifies the first decoded frame in a new chunk. The helper assumes a causal VAE with one first frame followed by groups of `stride` frames, so latent boundary b maps to 1 + (b−1) × stride. Use explicit indices for other VAE conventions. For Wan with 21 latents, 3 per chunk and stride 4, the indices are 9, 21, 33, 45, 57 and 69.

The default pixel protocol crops 12 pixels per edge. It divides each boundary's mean absolute RGB change by the average change at the two neighboring within-chunk VAE group boundaries, four frames on either side. R is the **average of those local ratios**. Use `crop` and `stride` to match the decoder. A missing or zero local denominator is an error. Files are decoded sequentially as RGB24. Array input defaults to THWC. Keep the decoder, frame rate, resolution, crop and video encoding consistent for both members of a pair.

## Batch scoring and review

```python
from seam_metrics import evaluate_batch, rank_clips, write_report

# candidate and standard are matched [B, T, C, H, W] arrays or tensors.
scores = evaluate_batch(candidate, reference=standard, chunk_size=3)
for row in rank_clips(scores, by="peak")[:8]:
    print(row["clip"], row["from_frame"], row["to_frame"], row["peak"])
write_report(scores, "review")
```

Use `videos=frames` for a pixel batch in BTHWC layout. Both batches need a leading batch axis. Use `layout="BCTHW"` for channel-first latents. A dictionary such as `{"clip01": "out/clip01.npy"}` also works. Supply the same clip IDs for references and any per-clip boundary map. Every paired clip needs a reference. To score unpaired clips, omit `reference` for the entire batch. The return value contains `clips` and `summary`.

Open `review/index.html` to switch between `peak` and `mean`. Paired rankings use the largest **signed** per-boundary ΔR or the clip's ΔR. Unpaired rankings use R. Results are ranked separately by mode and pairing. To select one domain in Python, use `rank_clips(scores, by="mean", mode="latent")`. A peak can highlight a local change that the mean dilutes. Review the suggested transition and sample lower-ranked clips too. A high score alone cannot establish a visible seam.

If a run already logged the mean absolute change at each transition, `evaluate_changes(changes, boundaries=[3, 6], reference_changes=baseline)` replays the latent score. Supply one value for each transition beginning with frame 0 to 1. For pixel traces use `mode="pixel"` with the original stride and crop. Crop must already have been applied when the changes were computed. Frequency bands require the original latents.

## Directories

```sh
seam-eval --videos outputs/ --reference standard/ --boundaries bounds.json --out results.json --plots timelines/
```

The command matches exact filenames in the two directories, non-recursively. Extra files in the reference directory are ignored. Supply an array such as `[13,29,45,61]` for all clips, or a map such as `{"a.mp4":[13,29,45,61],"b.mp4":[9,21,33,45,57,69]}`. Missing pairs raise an error. The output includes individual measurements, per-transition changes, per-boundary ratios and clip means. With two or more pairs, the summary reports a paired percentile interval for mean ΔR using 5,000 bootstrap draws, seed 42. Each file is one independent sampling unit. For multiple seeds of one input, group and average by input before resampling outside this CLI.

## Interpretation

Use identical model, initial frame, prompt, camera, sampler and random draws when comparing schedules. R measures relative boundary changes. Inspect the numerator, denominator, timeline and rendered video together. Faster within-chunk motion can lower the ratio. A negative ΔR alone does not establish better motion quality. Keep pixel and latent results separate. An intentional scene cut can also produce a large score.

The boundary-to-interior ratio follows Rahary et al., *Rethinking Video Autoencoders for Interactive World Models*. For the paired latent, spectral and VAE-aware protocols, see *Causality Lives Between Steps*.

## License

Apache-2.0. The distribution includes the license text. External models, weights and datasets retain their own terms.
