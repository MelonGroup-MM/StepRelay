# Validation

## 1.0 distributed checks

On 2, 3 and 4 H100 GPUs with PyTorch 2.9.1 and CUDA 12.9, the [NCCL test](../tests/nccl_smoke.py) matched single-GPU StepRelay exactly in all 96 configurations. Each GPU count covers four KV dtypes (FP16, BF16, FP32, FP64), four offsets and one or seven chunks. The synthetic sampler uses FP32 latents and a two-chunk history window. The [adapter example](../examples/custom_model.py) also matched every chunk on all three placements.

```sh
for n in 2 3 4; do
  torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node="$n" tests/nccl_smoke.py
done
```

Run from the repository root with the scheduler installed on a host with four available GPUs. These checks exercise transport and scheduling. The model quality and latency measurements below come from earlier releases.

## Paired quality checks

Each pair shares a checkpoint, initial image, conditioning, sampler and random draws. The candidate uses StepRelay at offset 0. The reference uses fully committed history. We counted a visible regression when the candidate showed a clear additional problem, such as a disappearing object or a sudden deformation. A change in camera path alone did not qualify.

| Checkpoint | Pairs | Decoded frames | Mean latent ΔR | Clear regressions | Additional uncertain cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| SolarWM Wan2.2-5B SGF Stage 2 | 64 | 81 | +0.0032 | 2 | 1 |
| minWM Hunyuan 1.5 Action2V DMD | 64 | 77 | +0.0070 | 0 | 0 |
| SolarWM-H3 Stage 2 | 64 | 73 | +0.0223 | 3 | 1 |

**What to inspect.** Wan showed a sudden appearance of trees one frame after a boundary and a disappearing cyclist. Neither was classified as an unambiguous jump on the exact boundary. A separate screen for periodic pauses flagged four extra candidates on Wan and nine pairs with pauses on both sides. Hunyuan had visible distortions in both outputs on 15 inputs. H3 showed one severe crop and two abrupt subject changes near the end. One of these had a negative clip-level ΔR.

**Interpretation.** ΔR is the candidate's boundary-to-interior transition ratio minus the reference ratio. It measures changes concentrated at chunk boundaries. The visual screen also covers problems elsewhere. Inspect the video and individual boundary scores together. A small mean or zero flagged examples cannot establish equivalence.

**Sampling and review.** Wan used 32 camera sequences with two seeds each. Hunyuan and H3 used the same 64 VBench-I2V image and prompt pairs with camera conditioning. Model-assisted visual review used keyframes and short windows. Wan review emphasized every boundary, while Hunyuan and H3 review sampled each clip and revisited suspicious segments. This was a screening exercise without an independent human panel. It can miss brief or subtle issues. The different inputs and review protocols preclude comparing the counts as model rankings.

**Provenance.** Wan ran on H100 GPUs with the 0.4.1 timestep precision fix. Its initial eight development runs used different seeds and are excluded here. Hunyuan and H3 use archived inference outputs. The first eight pairs per model were matched to the 0.4.1 integrations on H800 GPUs. The other 56 per model came from the earlier implementation of the same schedule. All 192 pairs matched on their first latent chunk. The table summarizes quality checks across implementations. It is separate from the paper's timing measurements.

## Implementation checks

- **Wan.** Eight paired runs with the corrected adapter reproduced the single-worker StepRelay latents on four pipeline workers. In the larger sample, eight fully committed controls reproduced the native sampler exactly. The scheduler uses the model dtype for generation and history encoding, and FP32 timesteps when adding noise.
- **Hunyuan.** One and four workers reproduced the same archived 20-frame latent tensor. A separate run exercised the launcher from image, text and camera inputs through decoding and paired scoring.
- **H3.** The callback runs inside the upstream four-way sequence-parallel sampler with CPU KV offload. It changes the history used during denoising. The tested setup used SDPA for the visible segments. The upstream environment may require FlashAttention. In a separate two-worker check of one H3 pair, both schedules agreed on their first chunk. Both diverged from the four-worker archive starting at that first chunk, before any history read. Keep the sequence-parallel configuration fixed within each comparison.
- **Metrics.** We rescored 64 stored pairs per model for Hunyuan and H3 with the 0.4.0 metric profiles. R and ΔR agreed with the archived NumPy measurements for every pair. A separate comparison with the original PyTorch evaluator on 384 latent clips across three schedules differed by less than 3.1 × 10⁻⁷ in R, ΔR and the transition means.

**Checking the metric.** Replaying stored frame differences for 192 pairs reproduced the original ratios and paired deltas at all 896 latent boundaries. In a retrospective check, inspecting the eight highest peak ΔR clips per model included four of five previously flagged regressions. Sorting by mean ΔR included two. The labels include subject loss and cropping, and the cutoff was chosen after inspection. These counts describe a review order. They cannot establish seam detection accuracy or a universal threshold.

**Pixel reproducibility.** Keep the PyAV and FFmpeg builds fixed across experiments. On one archived Wan pair with Python 3.12 and NumPy 2.5.5, pixel ΔR was 0.200698 with PyAV 15.1.0 and 0.200430 with PyAV 19.1.0. The candidate's decoded YUV420P bytes matched, but its converted RGB24 bytes differed. Latent ΔR was unchanged. Record the versions with `python -c "import av; print(av.__version__, av.library_versions)"` and score both videos of each pair in the same environment.

## GPU scaling checks

### H100 measurements

We used one node per model with H100 80 GB GPUs, CUDA 12.9 and PyTorch 2.9.1. Each model used eight inputs, batch size one, BF16 and four steps. For each input, we kept the checkpoint, conditioning, seed and random draws fixed across placements.

Wan used the same cached PyTorch implementation for both schedules. The standard and four-GPU timings used `torch` in 0.8.1. We measured StepRelay on one to three GPUs with `auto` in 0.8.2 and checked the four-GPU launcher with the new default. A wrapper normalized the FlashAttention 3 return format for SolarWM on both paths. Hunyuan used the upstream minWM operators in 0.8.1.

| Median denoising time | Standard, 1 GPU | StepRelay, 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wan 2.2, 81 frames | 2.709 s | 4.176 s | 2.506 s | 2.324 s | 1.411 s |
| Hunyuan 1.5, 77 frames | 14.000 s | 20.344 s | 13.401 s | 12.161 s | 7.961 s |

After one warmup per input and configuration, we timed three calls and took the median. Each call uses the slowest worker's time, including re-encoding, transfers and result distribution. Loading, input encoding, VAE decoding and file I/O are excluded. The table shows medians over inputs. The [speedups](../README.md#gpu-benchmarks) use the median of per-input ratios, each relative to the same clip's standard time. For Wan, turning off the optional optimizations only on the standard path gave a 4.596 s reference and a 3.26× combined speedup on four GPUs.

We compared full BF16 latent tensors with `torch.equal`. Standard decoding (offset 3) reproduced the upstream sampler on all 16 inputs. With StepRelay (offset 0), all 64 first chunks matched standard decoding. All 48 multi-GPU outputs matched their single-GPU StepRelay counterparts, including every later chunk. The CLI independently reproduced both outputs on one four-GPU input per model. These tests check numerical consistency across placements. See [paired quality checks](#paired-quality-checks) for visual differences between schedules.

### Earlier implementations

The following runs used different implementations, inputs or baselines. Compare configurations within each experiment.

**Wan on H800.** The 0.7.0 launcher ran one 81-frame input at 864 × 480. Each timing is the median of three denoising calls after one warmup. All outputs matched the stored latents for their respective schedules.

| Configuration | GPUs | Median denoising time |
| --- | ---: | ---: |
| Standard, stock operators in the paired run | 1 | 4.036 s |
| StepRelay, optimized operators in the paired run | 3 | 1.901 s |
| Standard, optimized operators in a separate check | 1 | 2.223 s |
| StepRelay, optimized operators in a single-worker simulation | 1 | 3.302 s |

The paired 2.12× speedup includes both operator optimizations and overlap. Use `--benchmark` with matching optimization modes to isolate scheduling. The single-worker simulation incurs extra encoding work without overlap.

**Hunyuan on H800.** We replayed one 77-frame input using the four-step DMD adapter at offset 0 with BF16 and PyTorch SDPA. Both worker counts reproduced the same candidate latents and the same fully committed reference latents, each matching its stored counterpart exactly. The two schedules agreed on the first chunk. Each timing is the median of three denoising passes after one warmup. The standard pass uses one GPU.

| Pipeline GPUs | Paired standard | StepRelay | Speedup |
| ---: | ---: | ---: | ---: |
| 2 | 13.728 s | 13.114 s | 1.05× |
| 3 | 13.670 s | 11.879 s | 1.15× |

This checks two placements on a single input. It cannot identify the fastest configuration for other inputs or hosts. Use the [benchmark option](models.md#choosing-gpus) with your own sampler and kernels.

**Wan on H100.** An earlier research implementation used four stages with one or two GPUs per stage. On eight 81-frame inputs, median paired speedups over one-GPU standard decoding were 1.96× on four GPUs and 1.90× on eight. The eight-GPU experiment used sequence parallelism within each stage. The current launcher uses one replica per worker and supports up to four workers per request.

## Check your own deployment

1. Start with matched conditioning, initial noise and all intermediate draws. Check the fully committed schedule against the native sampler before enabling early reads.
2. Verify the first chunk and compare one-worker and distributed StepRelay outputs. Device and attention kernel differences can affect floating-point agreement.
3. Score matched outputs with [seam-metrics](../seam_metrics/README.md). Inspect the largest local changes, small moving objects, occlusions, camera motion and a random sample of apparently good clips. Keep both halves of each pair.
4. Benchmark speed separately on the target hardware. Record checkpoint, clip length, number of devices, precision, kernels, warmup, synchronization points and which encoding or decoding stages are included.

## Installed package checks

The [CPU suite](../tests) covers the scheduler, five KV layouts, reference checks, two-, three- and four-process Gloo execution, the launcher and standalone metrics. See [development instructions](../CONTRIBUTING.md) for commands.

| Environment | Checks |
| --- | --- |
| Linux x86-64, Python 3.12, PyTorch 2.16 CPU | 145 passed on 0.8.1 including 2, 3 and 4 Gloo workers. Wan and Hunyuan launch previews passed for 1–4 devices. |
| macOS arm64, Python 3.12, PyTorch 2.8 | 164 passed with both 1.0.0 wheels. The CPU example also produced an offline report. |
| Standalone metrics, Python 3.9 on macOS | 66 passed with seam-metrics 1.0.0. The BF16 fixture requires PyTorch and ran in the full suite. |

The benchmark tests simulate the CUDA allocator and cross-worker maximum. Real memory and latency measurements require an actual GPU run. On one Apple silicon machine, importing PyTorch 2.16 alone aborted in Xbyak. If you encounter this on the CPU example, use a fresh Python 3.12 environment and run `python -m pip install "torch==2.8.0" ./steprelay ./seam_metrics` from the repository root.
