# Quick start

Run the commands below from the repository root. Use [the adapter guide](adapters.md) to plug in an existing model or [the standalone evaluator](../seam_metrics/README.md) to score videos you already have.

## Choose a starting point

Install just the packages you need. The scheduler distribution is `steprelay-video` and the Python import is `steprelay`.

| Goal | Install | First example |
| --- | --- | --- |
| Try the scheduler on a CPU | `python -m pip install ./steprelay` | `python examples/custom_model.py` |
| Generate videos in an existing model environment | `python -m pip install './steprelay[run]'` | [Generate a matched pair](#generate-a-matched-pair) |
| Measure temporal seams with NumPy | `python -m pip install ./seam_metrics` | [Array API](../seam_metrics/README.md#latent-protocol) |
| Score MP4 or safetensors files on a CPU | `python -m pip install './seam_metrics[video,tensors]'` | [Score an existing pair](#score-an-existing-pair) |

You can also install the wheels from the [1.0.0 release](https://github.com/MelonGroup-MM/StepRelay/releases/tag/v1.0.0) without a checkout. In the download directory, run `python -m pip install steprelay_video-1.0.0-py3-none-any.whl seam_metrics-1.0.0-py3-none-any.whl`. Check the versions with `steprelay-run --version` and `seam-eval --version`. The examples below use the source checkout.

## Try it on a CPU

From the repository root, run a tiny causal model through its native sampler and StepRelay, then inspect the boundary scores. This check needs no model weights.

```sh
python -m pip install ./steprelay ./seam_metrics
python examples/custom_model.py --report review
```

Open `review/index.html` in your browser. This synthetic run checks the integration. GPU speed and video quality require a real checkpoint. Use a fresh report directory when repeating the command. See the [tested CPU environments](validation.md#installed-package-checks) if PyTorch fails to import on Apple silicon.

## Model support

| Checkpoint | Entry point | Execution |
| --- | --- | --- |
| [SolarWM Wan2.2-5B SGF Stage 2](models.md#solarwm-wan22-5b) | `steprelay-run wan` or `accelerate(runtime)` | 81 frames, 1 GPU for checks, 2–4 for pipelining |
| [minWM Hunyuan 1.5 Action2V DMD](models.md#minwm-hunyuan-15) | `steprelay-run hunyuan` or `accelerate(model)` | 77 frames, 1 GPU for checks, 2–4 for pipelining |
| [SolarWM-H3 Stage 2](models.md#solarwm-h3) | `SolarH3()` or `compare_h3(...)` | **Experimental.** History selection inside the upstream sequence-parallel rollout |

H3 retains the upstream execution order and has no step-parallel speedup claim. These integrations target the specific autoregressive checkpoints above. A separate [SparkStreamer integration proposal](https://github.com/AlibabaResearch/SparkDiffusion/pull/8) lives in SparkDiffusion.

[Quality checks on 64 pairs per model](validation.md#paired-quality-checks) found occasional object changes on Wan and cropping or deformation on H3. Hunyuan showed some distortions in both decoders. Inspect matched videos on your target inputs before deployment.

## Choose GPUs

Each GPU must fit a full replica. At offset 0, `--gpus auto` uses up to four visible GPUs per request. On shared hosts, set `CUDA_VISIBLE_DEVICES` first. Use `--dry-run` for placement, `--preflight` with your full command for path and dependency checks, and `--benchmark` for latency. See [how to benchmark](models.md#choosing-gpus) and [measurement details](validation.md#gpu-scaling-checks).

For the four-step models, use `--gpus 1 --offset 3` for serial decoding. Two GPUs give a modest gain. With three GPUs, two steps still share a worker. Four GPUs give each step its own worker. See the [measured speedups](../README.md#gpu-benchmarks).

In the [schedule diagram](schedule.svg), chunk B starts in slot 3 after A's first clean prediction has been encoded. In slot 4, B reads the next prediction. Its last step reads A's final history. The slots describe dependency order. Communication and kernel times determine actual latency.

## Generate a matched pair

Start with a working [SolarWM environment](models.md#solarwm-wan22-5b). Put the upstream checkout on `PYTHONPATH`. Set `BASE` to the Wan 5B base directory and `CHECKPOINT` to the 81-frame SGF Stage 2 live student file. Choose a new output directory.

```sh
python -m pip install './steprelay[run]' './seam_metrics[video,tensors]'
steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" \
  --image first.png --prompt "The camera moves along a tree-lined street." \
  --seed 42 --compare --out runs/clip01
seam-eval --run runs/clip01 --report scores --plots plots
```

Replace `--compare` with `--benchmark` to time both schedules. The reported speedup covers denoising, including KV refresh and communication. It excludes model loading and codecs.

`--compare` adds a fully committed single-worker reference with matched inputs and random draws. The output directory contains `candidate.mp4`, `standard.mp4`, corresponding latent tensors and a `run.json` manifest. Check `first_chunk` in the manifest before interpreting scores. With no previous chunk to read, both schedules should agree there. Omit `--compare` for generation alone.

**Wan performance.** On supported NVIDIA BF16 runs, `--wan-optimizations auto` uses incremental KV updates and shares camera transforms and rotary grids across layers. PyTorch applies the rotary embeddings. `--benchmark` uses matching optimization settings on both sides. Add `--stock-reference` to compare optimized StepRelay with a single GPU running the standard schedule with these optimizations disabled. See [Wan optimization modes](models.md#wan-optimization-modes).

## Score an existing pair

Use clips with matched conditions and seeds. These examples use the 77-frame Hunyuan recipe.

```sh
seam-eval --video output.mp4 --reference standard.mp4 \
  --boundaries 13,29,45,61 --out pixel.json --plots timelines
seam-eval --latents output.safetensors --reference standard.safetensors \
  --profile hunyuan --bands --out latent.json
```

Each boundary is the zero-based index of the first frame in a new chunk. Check `delta_per_boundary` for local jumps that a clip mean can hide. The [evaluation guide](../seam_metrics/README.md#interpretation) describes how to interpret the ratios.

## Review a batch

For paired 81-frame Wan outputs, match filenames across the two folders and choose a new report directory.

```sh
seam-eval --videos candidate/ --reference standard/ --profile wan --report batch --top 8
```

Open `batch/index.html`. The report ranks clips by the largest signed increase at any boundary. Click a transition to inspect the candidate and reference traces. CSV and JSON exports are in the same directory. For a single CSV, replace `--report batch --top 8` with `--out scores.csv`.

![Offline review of six synthetic pairs, with the largest increase at frame 33.](seam-report.png)

[Batch scoring in Python](../seam_metrics/README.md#batch-scoring-and-review) · [Measurement protocol](validation.md) · [Back to StepRelay](../README.md)
