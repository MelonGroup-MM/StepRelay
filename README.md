# StepRelay

[Paper (arXiv:2612.41961)](https://arxiv.org/abs/2612.41961) · [PDF](https://arxiv.org/pdf/2612.41961) · [BibTeX](#paper-and-license) · [v1.0.0](https://github.com/MelonGroup-MM/StepRelay/releases/tag/v1.0.0)

**Training-free multi-GPU inference for autoregressive video diffusion.** Start the next chunk before the previous one finishes. Each denoising step reads a refreshed clean prediction through the model's own KV cache.

[中文快速开始](docs/zh.md) · [Connect your model](#connect-your-own-model) · [GPU benchmarks](#gpu-benchmarks) · [Evaluate seams](#evaluate-temporal-seams) · [Quick start](docs/quickstart.md)

![StepRelay starts chunk B as soon as chunk A's first clean prediction has been encoded. Later steps read updated predictions.](docs/schedule.svg)

## Connect your own model

From the repository root, install the scheduler and the optional evaluation tool.

```sh
python -m pip install ./steprelay ./seam_metrics
```

Keep your sampler, conditioning and VAE. If your model exposes `num_steps`, `chunk_size`, `denoise_step(x, ctx)` and `encode_clean(clean, ctx)`, use `runner = accelerate(model)`. Otherwise, bind two existing methods as in this [runnable example](examples/custom_model.py).

```python
import torch
from examples.custom_model import TinyVideoModel
from steprelay import accelerate, bind_step

model = TinyVideoModel()  # Replace with your model.
runner = accelerate(
    model,
    num_steps=4,
    chunk_size=3,  # latent frames per chunk
    denoise_fn=bind_step(model.sample_step, "step", "condition", "cache"),
    encode_fn=bind_step(model.update_history, "cache"),
)
noise = torch.randn(1, 12, 4, 8, 8)  # [B, T, C, H, W]
candidate, standard = runner.compare(noise, condition=0.25, seed=42)
```

`sample_step` returns the clean prediction and next noisy input. `update_history` returns the updated clean KV cache. Use `runner.generate` for a single pass.

This example runs locally. [Check against your native sampler](docs/adapters.md#4-verify-before-parallelizing) before setting `distributed=True` on each NCCL rank with one model replica per GPU.

**Built-in adapters** · [SolarWM Wan2.2-5B SGF](docs/models.md#solarwm-wan22-5b) · [minWM Hunyuan 1.5 DMD](docs/models.md#minwm-hunyuan-15) · [SolarWM-H3](docs/models.md#solarwm-h3) (experimental, history selection only)

## GPU benchmarks

**Use four GPUs for the lowest latency on these four-step models.** On one GPU, use standard decoding for speed. History refresh adds work without overlap.

| Speedup over single-GPU standard decoding | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: | ---: |
| Wan 2.2 · 81 frames | 0.65× | 1.08× | 1.17× | **1.92×** |
| Hunyuan 1.5 · 77 frames | 0.69× | 1.04× | 1.15× | **1.76×** |

These StepRelay 0.8.x results are medians over eight paired H100 runs per model, including KV refresh and communication. Both decoders use the same operator optimizations. With those optimizations disabled on the baseline only, Wan reached **3.26×** on four GPUs.

All 48 multi-GPU runs matched single-GPU **StepRelay** latents exactly. Later chunks can differ from standard decoding, so review matched clips on your inputs. [Measurement protocol](docs/validation.md#gpu-scaling-checks) · [Quality checks](docs/validation.md#paired-quality-checks)

## Evaluate temporal seams

[seam-metrics](seam_metrics/README.md) works independently with any decoder. It compares frame changes across chunk boundaries with changes within chunks. A positive $\Delta R = R_{\mathrm{candidate}} - R_{\mathrm{standard}}$ indicates a larger boundary ratio than the reference.

**From the latents above**

```python
from seam_metrics import evaluate_batch

scores = evaluate_batch(candidate, reference=standard, chunk_size=runner.chunk_size)
print(scores["summary"]["mean_delta_R"])
```

**From matched MP4s** with the 81-frame Wan layout

```sh
python -m pip install './seam_metrics[video]'
seam-eval --video output.mp4 --reference standard.mp4 --profile wan --report scores
```

Open `scores/index.html` to find the boundary with the largest increase. For other chunk layouts, [specify the boundaries](seam_metrics/README.md#pixel-protocol).

<details>
<summary>Preview the offline report on six synthetic video pairs</summary>

![The review ranks six clips by their largest boundary increase and highlights the transition from frame 32 to 33.](docs/seam-report.png)

</details>

## Paper and license

If you use StepRelay or the seam metrics, please cite [*Causality Lives Between Steps: What Autoregressive Video Diffusion Needs from Its Past*](https://arxiv.org/abs/2612.41961).

```bibtex
@misc{zhang2026causalitylivesstepsautoregressive,
  title         = {Causality Lives Between Steps: What Autoregressive Video Diffusion Needs from Its Past},
  author        = {Zekun Zhang and Yixiang Cai and Zhenyi Deng and Tianle Liu and Tianxiang Wang and Zhengyang Huang and Yuxi Liu and Kun Yuan},
  year          = {2026},
  eprint        = {2612.41961},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.41961}
}
```

[Citation](CITATION.cff) · [Apache-2.0](LICENSE) · [Upstream licenses](docs/attribution.md) · [Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
