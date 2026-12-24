# StepRelay

**Training-free pipelining for autoregressive video diffusion.** Start the next chunk while its predecessor is still denoising. Each step reads an updated clean prediction encoded in the model's native KV format.

[中文快速开始](docs/zh.md) · [Models](docs/models.md) · [Adapter guide](docs/adapters.md) · [Seam metrics](seam_metrics/README.md) · [Validation](docs/validation.md) · [Citation](CITATION.cff) · [Apache-2.0](LICENSE)

![Three video chunks scheduled over four GPU workers. Chunk B starts in slot 3 after GPU 0 has encoded the first clean prediction for A.](docs/schedule.svg)

In slot 3, B can start from A’s first clean prediction. In slot 4, B’s second step reads the next prediction from A. The last step uses A’s final history. The diagram shows the dependency order for three chunks. Actual latency depends on hardware and communication.

## Try it on a CPU

From the repository root, run a tiny causal model through its native sampler and StepRelay, then inspect the boundary scores. This check needs no model weights.

```sh
python -m pip install ./steprelay ./seam_metrics
python examples/custom_model.py --report review
```

Open `review/index.html` in your browser. This synthetic run checks the integration. GPU speed and video quality require a real checkpoint. Use a fresh report directory when repeating the command. See the [tested CPU environments](docs/validation.md#installed-package-checks) if PyTorch fails to import on Apple silicon.

**Only need the metric?** Install [seam-metrics](seam_metrics/README.md) on its own. It works with other decoders and needs only NumPy for array inputs.

## Choose a starting point

Install just the packages you need. The scheduler distribution is `steprelay-video` and the Python import is `steprelay`.

| Goal | Install | First example |
| --- | --- | --- |
| Try the scheduler on a CPU | `python -m pip install ./steprelay` | `python examples/custom_model.py` |
| Generate videos in an existing model environment | `python -m pip install './steprelay[run]'` | [Generate a matched pair](#generate-a-matched-pair) |
| Measure temporal seams with NumPy | `python -m pip install ./seam_metrics` | [Array API](seam_metrics/README.md#latent-protocol) |
| Score MP4 or safetensors files on a CPU | `python -m pip install './seam_metrics[video,tensors]'` | [Score an existing pair](#score-an-existing-pair) |

## Model support

| Checkpoint | Entry point | Execution |
| --- | --- | --- |
| [SolarWM Wan2.2-5B SGF Stage 2](docs/models.md#solarwm-wan22-5b) | `steprelay-run wan` or `accelerate(runtime)` | 81 frames, 1 GPU for checks, 2–4 for pipelining |
| [minWM Hunyuan 1.5 Action2V DMD](docs/models.md#minwm-hunyuan-15) | `steprelay-run hunyuan` or `accelerate(model)` | 77 frames, 1 GPU for checks, 2–4 for pipelining |
| [SolarWM-H3 Stage 2](docs/models.md#solarwm-h3) | `SolarH3()` or `compare_h3(...)` | **Experimental.** History selection inside the upstream sequence-parallel rollout |

**Choosing GPUs.** Wan and Hunyuan default to `--gpus auto`. For the default four-step schedule, start with four GPUs if available. Two or three GPUs share steps. **One GPU cannot accelerate the pipeline** and re-encoding may slow it down. Limit shared hosts with `CUDA_VISIBLE_DEVICES`. Run `steprelay-run wan --dry-run` to preview the mapping, then use `--benchmark` on your own inputs to measure the benefit. See [GPU selection](docs/models.md#choosing-gpus).

H3 retains the upstream execution order and has no step-parallel speedup claim. These integrations target the specific autoregressive checkpoints above.

[Archived GPU measurements](docs/validation.md#gpu-scaling-checks) list the implementation and optimization settings for each run. Use `--benchmark` to measure both schedules on your hardware. The launcher reports the largest per-device PyTorch memory peak for each schedule.

[Quality checks on 64 pairs per model](docs/validation.md#paired-quality-checks) found occasional object changes on Wan and cropping or deformation on H3. Hunyuan showed some distortions in both decoders. Inspect matched videos on your target inputs before deployment.

## Generate a matched pair

Start with a working [SolarWM environment](docs/models.md#solarwm-wan22-5b). Put the upstream checkout on `PYTHONPATH`. Set `BASE` to the Wan 5B base directory and `CHECKPOINT` to the 81-frame SGF Stage 2 live student file. Choose a new output directory.

```sh
python -m pip install './steprelay[run]' './seam_metrics[video,tensors]'
steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" \
  --image first.png --prompt "The camera moves along a tree-lined street." \
  --seed 42 --compare --out runs/clip01
seam-eval --run runs/clip01 --report scores --plots plots
```

Each GPU must fit a full model. Replace `--compare` with `--benchmark` to time both schedules. The reported speedup covers denoising, including KV refresh and communication. It excludes model loading and codecs.

`--compare` adds a fully committed single-worker reference with matched inputs and random draws. The output directory contains `candidate.mp4`, `standard.mp4`, corresponding latent tensors and a `run.json` manifest. Check `first_chunk` in the manifest before interpreting scores. With no previous chunk to read, both schedules should agree there. Omit `--compare` for generation alone.

**Wan performance.** On compatible NVIDIA GPUs, the launcher enables KV and position caching and can fuse RoPE with Triton. `--benchmark` uses matching optimization settings on both sides. Add `--stock-reference` to compare optimized StepRelay with a single GPU running the standard schedule with these optimizations disabled. See [Wan optimization modes](docs/models.md#wan-optimization-modes).

## Connect your own model

If your model exposes `num_steps`, `chunk_size`, `denoise_step(x, ctx)` and `encode_clean(clean, ctx)`, use `runner = accelerate(model)`. For a model with `sample_step(x, step, prompt, past)` and `update_history(clean, past)`, bind the existing methods directly. Keep the model's sampler and VAE.

```python
from steprelay import accelerate, bind_step

runner = accelerate(
    model,
    num_steps=4,
    chunk_size=3,
    denoise_fn=bind_step(model.sample_step, "step", "condition", "cache"),
    encode_fn=bind_step(model.update_history, "cache"),
)
candidate, standard = runner.compare(
    noise, condition=condition, reference=native_latents, seed=42
)
```

`sample_step` returns the clean prediction and the next noisy input. `update_history` returns the updated clean KV cache. On a local runner, pass matching native serial latents to verify the entire standard output and check first-chunk agreement in the same comparison. Omit `reference` for later comparisons. Use `runner.generate` for one pass. The [adapter guide](docs/adapters.md) covers custom callbacks, five cache layouts, matched randomness and distributed inference.

## Score an existing pair

Use clips with matched conditions and seeds. These examples use the 77-frame Hunyuan recipe.

```sh
seam-eval --video output.mp4 --reference standard.mp4 \
  --boundaries 13,29,45,61 --out pixel.json --plots timelines
seam-eval --latents output.safetensors --reference standard.safetensors \
  --profile hunyuan --bands --out latent.json
```

`R` measures how much frames change at chunk boundaries relative to changes within chunks. `delta_R` subtracts the reference ratio. Inspect `delta_per_boundary` to find local jumps that the average can hide. Each boundary is the zero-based index of the first frame in a new chunk. To score two directories of matching filenames, run `seam-eval --videos candidate/ --reference standard/ --profile wan --out scores.csv`. Each row gives the clip score and the boundary with the largest signed increase. Add `--report scores --top 8` to list the largest local peaks and create an offline review at `scores/index.html` with CSV and JSON exports. In Python, pass both batched outputs to `evaluate_batch(candidate, reference=standard, chunk_size=runner.chunk_size)` from `seam_metrics`. See [profiles and batch scoring](seam_metrics/README.md) for other layouts.

## License and citation

StepRelay and seam-metrics are distributed under [Apache-2.0](LICENSE). Model code, checkpoints and datasets are obtained separately under their [upstream terms](docs/attribution.md). The accompanying paper is *Causality Lives Between Steps: What Autoregressive Video Diffusion Needs from Its Past*. See [CITATION.cff](CITATION.cff) for the authors, [release notes](CHANGELOG.md) for changes and [CONTRIBUTING.md](CONTRIBUTING.md) for local checks.
