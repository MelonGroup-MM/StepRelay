# Running the model adapters

Install each upstream project in its own environment, including its model dependencies and checkpoints. Then install this repository's packages from its root. H3 uses the upstream sequence-parallel runtime. The current distributed implementation requires model replicas that individually fit on a GPU. All ranks need access to the same input files.

```sh
python -m pip install './steprelay[run]' './seam_metrics[video,tensors]'
```

Use model inputs you are authorized to use. The examples read local paths, leave the upstream checkouts unchanged and save only the requested outputs. No sample cache or private training loader is needed.

## Choosing GPUs

Run `steprelay-run wan --dry-run` or `steprelay-run hunyuan --dry-run` before loading weights. The default `--gpus auto` uses the first visible devices, up to `4 - offset`. This is a starting configuration based on the schedule. It does not check free memory, competing jobs or interconnect speed. Use `CUDA_VISIBLE_DEVICES` to restrict a job to its allocated GPUs. Each device must fit a full replica.

| Visible GPUs | Step 0, 1, 2, 3 on local ranks at offset 0 | Guidance |
| ---: | --- | --- |
| 1 | `0 0 0 0` | Verify the schedule. No pipeline speedup. Re-encoding can add latency. |
| 2 | `0 0 1 1` | Share adjacent steps. Benchmark for your input length. |
| 3 | `0 0 1 2` | Two steps still share a worker. A third device may add little. |
| 4 | `0 1 2 3` | Start here for a single low-latency request. |
| 5 or more | `0 1 2 3` | Use extra devices for separate requests. With eight, try two independent groups of four. |

Set `--gpus 1` through `--gpus 4` to override the count. The mapping preserves the requested history policy. For fully committed decoding use `--gpus 1 --offset 3` without pairing. H3 uses upstream sequence parallelism and has no step placement option.

Add `--preflight` to a complete generation command to check visible GPU count, required file and directory paths, module availability and output path conflicts. This prints a JSON plan, leaves the output directory untouched and starts no workers. It cannot verify checkpoint contents or available VRAM. Remove the flag to run. The launcher explicitly requests one node for both schedules, even inside a multi-node allocation.

In Python, `from steprelay import device_plan` and `device_plan("wan", visible_gpus=8)` preview an eight-device host. Without a count the planner queries CUDA. A CPU-only host can preview plans with `cuda_count_sufficient=false`. No workers start during a preview.

**Measure on your hardware.** Replace `--compare` with `--benchmark`. Both schedules use the same conditioning and random draws. Each runs one warmup and three timed passes. `run.json` stores the individual times, medians and single-GPU standard time divided by candidate time. Timing covers denoising, KV refresh and communication, taking the slowest rank per pass. It excludes worker startup, loading, input encoding, VAE decoding and file I/O. A ratio below one means standard decoding was faster.

For a hardware comparison, keep the same input, seed, offset, precision and kernels. Change only `--gpus` and use a new output path for each count. Run `seam-eval --runs runs --report report` to inspect speed by GPU count, first-chunk agreement and boundary scores. Repeating the same input checks execution and adds no independent evidence of quality.

For a four-GPU Wan host with the inputs below available, run the same request once per placement. Use a new parent directory for each experiment.

```sh
for n in 1 2 3 4
do
  steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" \
    --image first.png --prompt "The camera moves forward." --seed 42 \
    --gpus "$n" --benchmark --out "runs/wan-$n" || exit 1
done
seam-eval --runs runs --report results
```

### Reading a benchmark

`run.json` stores `steprelay_version`, the warmup count, per-repeat latencies, median, device name for rank zero, PyTorch and CUDA versions, and `peak_allocated_bytes` for each schedule. The peak is the largest PyTorch allocation total on any single worker across measured denoising calls. It includes resident weights. Other processes, allocator reserve, external CUDA allocations and codec work are outside that measurement.

`seam-eval --runs runs --report results` exports `standard_peak_gib`, `candidate_peak_gib` and the corresponding `*_denoising_fps` columns in `clips.csv`. The rate divides decoded frame count by median denoising seconds. It excludes the time to decode frames. A paired run has one timing record even when the CSV has separate latent and pixel rows. Keep optimization settings and checkpoint fixed when comparing GPU counts. For a reproducible comparison select a fixed GPU set, and change only `--gpus`. Check the output for numerical drift as well as time.

## Wan optimization modes

Wan has two independent controls. `--gpus` assigns steps to devices. `--wan-optimizations` controls per-forward optimizations for the SolarWM Wan2.2-5B SGF adapter. Hunyuan and H3 keep their original operators.

| Flag | Behavior |
| --- | --- |
| `--wan-optimizations auto` (default) | Enable incremental KV writes, host-side index counters and per-forward caching of camera transforms and rotary grids on supported NVIDIA BF16 runs. Apply the cached grid with PyTorch. |
| `--wan-optimizations torch` | Explicitly select the same cached PyTorch path as `auto`. Existing commands keep working. |
| `--wan-optimizations off` | Restore the previous adapter implementation, including full history writes and the upstream position functions. |

Use `accelerate(runtime, wan_optimizations="auto")` for a loaded Wan runtime. Use `torch.no_grad()` for the full path. Under `torch.inference_mode()` tensor version counters are unavailable, so the fast path keeps only the KV and index optimizations. The position cache temporarily wraps two SolarWM functions during a forward and clears its entries on exit. Run one request at a time per worker. The cached rotary path expects one video with a contiguous position grid. Other layouts use the upstream operator. Distributed runs use PyTorch point-to-point communication and one process per GPU.

**Benchmark interpretation.** Add one of these options to a Wan generation command. Use a different output folder per measurement.

| Options | Candidate | Single-GPU reference | Meaning |
| --- | --- | --- | --- |
| `--benchmark` | auto | auto | Benefit over standard decoding with the same optimization settings |
| `--benchmark --stock-reference` | auto | off | Total speedup including per-forward optimizations |
| `--benchmark --wan-optimizations off` | off | off | Compare the two schedules in the original adapter |

The reference runs the fully committed schedule inside this package. It shares the input, sampler, precision and runtime with the candidate. `--stock-reference` disables the Wan optimizations for that pass. `run.json` records requested modes under `wan_optimizations` and each timed worker's selected backend under `denoising`. Use separate experiment directories when changing reference settings. Measure the denoising interval separately from model loading and video decoding.

## Running from an image

Use `steprelay-run` once per request, outside `torchrun`. The launcher runs encoding, denoising and VAE decoding in separate processes, releasing the previous stage's GPU memory before starting the next. Select a new output directory. Saved runs contain tensors with key `z` in BTCHW format and a JSON description of the geometry.

- `--compare` also runs a one-GPU reference with all reads from the finalized preceding chunks. It reuses the candidate's seed and conditioning. The optional `--offset` ranges from 0 to 3. A paired candidate must use 0, 1 or 2.
- `--condition input.safetensors` replaces the image, prompt and camera with encoded inputs. Combine this with `--latents-only` to skip both codecs and omit `--base`.
- `--out` must be a new path. The intermediate input tensor file is discarded after successful generation. User-supplied files are left intact.

With `--compare`, `run.json` records `first_chunk.exact_match` and `first_chunk.max_abs_diff`. The first chunk has no previous history, so a discrepancy there warrants checking the pairing, precision and kernels. A finite difference triggers a warning and leaves both outputs available. A match is a useful consistency check, but later frames can still diverge.

The Python launcher accepts the same options, with underscores in keyword names.

```python
from steprelay import generate
from seam_metrics import evaluate_run

folder = generate(
    "hunyuan",
    base=base_dir,
    checkpoint=dmd_dir,
    image="first.png",
    prompt="A smooth tracking shot.",
    gpus=4,
    compare=True,
    out="runs/clip01",
)
report = evaluate_run(folder)
print(report["latent"]["delta_R"], report["pixel"]["delta_R"])
```

## minWM Hunyuan 1.5

The tested [minWM source snapshot](https://github.com/shengshu-ai/minWM/tree/2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff) provides the encoder, Action2V sampler and VAE. Follow its environment setup, then install `imageio` and `imageio-ffmpeg` for MP4 export. Put the upstream checkout on `PYTHONPATH` if it is not installed. Prepare the [Action2V DMD weights](https://huggingface.co/MIN-Lab/minWM) locally. Set `BASE` to the HunyuanVideo-1.5 directory containing `vae`, `text_encoder/llm` and `vision_encoder/siglip`. Set `DMD` to the directory containing the DMD transformer's config and weights. The test used the SigLIP SO400M patch14 384 encoder.

The PRoPE camera path uses the minWM trajectory syntax and must cover 19 movements. The default `w*19` moves forward. The four-step Euler solver produces 20 latent frames and the VAE decodes 77 frames at 16 fps.

```sh
steprelay-run hunyuan --base "$BASE" --checkpoint "$DMD" \
  --image first.png --prompt "The camera moves forward along the street." \
  --camera 'w*19' --gpus 4 --compare --out runs/clip01
seam-eval --run runs/clip01 --plots plots --out scores.json
```

For an existing minWM model, pass the initialized `ARHunyuanVideo_1_5_DiffusionTransformer` in evaluation mode with PRoPE and four frames per block. Use a prepared minWM batch on the same CUDA device and BF16 noise shaped `[1,20,32,30,52]`. The initial noise determines the sample for the deterministic Euler solver. The binding creates the HYAdapter and solver.

```python
from steprelay import accelerate

latents = accelerate(model).generate(noise, batch=batch)
```

The individual preparation and denoising commands remain available in `python -m steprelay.runners.minwm_io` and `python -m steprelay.runners.minwm_hunyuan`.

## SolarWM Wan2.2-5B

The tested [SolarWM source snapshot](https://github.com/Junchao-cs/SolarWM/tree/162c21ec11011aeae80d3c622a1a8eb6905f9daa) supplies the camera-conditioned Wan model. Set `SOLAR` to the checkout and `CHECKPOINT` to the [81-frame SGF Stage 2](https://huggingface.co/junchaoh-cs/SolarWM-Wan2.2-5B) live student model.pt. Follow upstream access and installation instructions. This path uses the autoregressive student checkpoint with a six-chunk fused PRoPE cache and no attention sink. A standard bidirectional Wan checkpoint lacks this interface.

Set `BASE` to the SolarWM-5B-base folder containing `vae/Wan2.2_VAE.pth`, `tokenizer` and `text_encoder/models_t5_umt5-xxl-enc-bf16.pth`. The first frame is center-cropped to 864 × 480. The optional NPZ must contain `c2w` with at least 81 poses sampled at 16 fps. Omitting it keeps the camera static. The checkout provides the inference YAML. Supply `--config` if it is outside the package source tree.

```sh
export PYTHONPATH="$SOLAR:$PYTHONPATH"
steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" \
  --image first.png --prompt "A forward tracking shot." --camera camera.npz \
  --gpus 4 --compare --out wan/clip01
seam-eval --run wan/clip01 --plots wan-plots --out wan-scores.json
```

For an existing SolarWM runtime with a loaded student, denoising schedule and cache allocators, pass the prepared tensors directly. Use BF16 noise shaped `[1,21,48,30,54]` on the model device.

```python
from steprelay import accelerate

runner = accelerate(runtime)
latents = runner.generate(
    noise, condition=condition, camera=camera, first_latent=first_latent, seed=42
)
```

Alternatively, save one upstream encoded case from your inference script. `first_latent` must be the encoded **first frame only**, and the camera arrays must be in SolarWM's token-aligned format.

```python
from safetensors.torch import save_file

save_file(
    {
        "first_latent": first_latent.contiguous(),  # [1,1,48,30,54], bf16
        "prompt_embeds": condition["prompt_embeds"].contiguous(),  # [1,512,4096], bf16
        "viewmats": camera["viewmats"].contiguous(),  # [1,8505,4,4], fp32
        "K": camera["K"].contiguous(),  # [1,8505,3,3], fp32
    },
    "wan-input.safetensors",
)
```

```sh
export PYTHONPATH="$SOLAR:${PYTHONPATH:-}"
CONFIG="$SOLAR/configs/solar_wm/wan22_ti2v_5b/infer_stage2_sgf_81f.yaml"
torchrun --standalone --nnodes=1 --node-rank=0 --nproc_per_node=4 --module steprelay.runners.solar_wan --config "$CONFIG" --checkpoint "$CHECKPOINT" --condition wan-input.safetensors --seed 42 --warmup 1 --repeats 3 --out wan.safetensors
torchrun --standalone --nnodes=1 --node-rank=0 --nproc_per_node=1 --module steprelay.runners.solar_wan --config "$CONFIG" --checkpoint "$CHECKPOINT" --condition wan-input.safetensors --seed 42 --offset 3 --warmup 1 --repeats 3 --out wan-standard.safetensors
seam-eval --latents wan.safetensors --reference wan-standard.safetensors --chunk-size 3 --bands --out wan.json
```

The runner prints wall time around denoising, including communication, cache construction and final result distribution. With no FlashAttention installed, it temporarily routes fixed-length cross-attention through SolarWM's SDPA dispatcher inside the example process. Decoding to MP4 remains with the native Wan VAE. Use `--offset 1` to delay the first history read by one extra pass.

## SolarWM-H3

Use a **fresh** callback per generation with the upstream full-length SGF sampler. Keep the native H3 sequence-parallel process group and the standard input preparation. The callback selects re-encoded history versions using the same scheduler. It does not split denoising across GPUs. The default CPU offload bounds GPU memory at the cost of more transfers.

```python
from steprelay.adapters import SolarH3
from solar.backends.minimax_h3.sgf_rollout import h3_sgf_rollout

result = h3_sgf_rollout(
    student=model,
    inputs=inputs,
    noise=noise,
    exit_index=3,
    generator=generator,
    video_shift=12.0,
    output_device="cpu",
    inference_full_length=True,
    inference_forward=SolarH3(),
)
```

For the paper's 73-frame comparison, use `result.cache_target[:, :, :22]` with `layout="BCTHW"` and `chunk_size=5`. The final evaluated chunk is partial.

### Compare two H3 schedules

The `compare_h3` function starts from an initialized Stage 2 student, prepared `H3SGFInputs`, initial video noise and the generator state immediately after drawing that noise. It uses a new callback and a copy of the same random state for each pass. The reference uses `offset=3` and the candidate uses `offset=0`. Both use CPU KV offload. Keep the sequence-parallel group size and attention kernels identical for both passes.

Call it on **every** sequence-parallel rank with matching inputs. This comparison uses 25 latent frames in five complete chunks. Both camera tensors must cover the anchor and the 25 rollout frames. The checked noise shape is `[1,24,25,48,84]`. Only the first 22 frames enter the paired metric.

```python
import torch.distributed as dist
from steprelay.adapters import compare_h3

candidate, standard = compare_h3(model, inputs, noise, generator)
if not dist.is_initialized() or dist.get_rank() == 0:
    from seam_metrics import evaluate

    result = evaluate(candidate, reference=standard, profile="h3")
    print(result["delta_R"], result["delta_per_boundary"])
```

The H3 profile uses BCTHW latent tensors with boundaries at 5, 10, 15 and 20. For saved tensors with key `z`, run `seam-eval --latents candidate.safetensors --reference standard.safetensors --profile h3`. The 73-frame decode uses a different time mapping from Wan and Hunyuan. Use verified boundary indices for the particular decoder when scoring pixels.
