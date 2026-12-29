# steprelay-video

A PyTorch scheduler for causal video models with clean history. The distribution is `steprelay-video` and the Python module is `steprelay`. Install this directory with `python -m pip install .`.

## Connect a new model

If your model defines `denoise_step(x, ctx)`, `encode_clean(clean, ctx)`, `num_steps` and `chunk_size`, call `accelerate(model)`. Supply missing sizes as keyword arguments. For existing `sample_step(x, step, prompt, past)` and `update_history(clean, past)` methods, bind the arguments they need.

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

Provide `native_latents` from your matching serial decoder for at least two chunks. Local `compare` checks the standard pass against this optional reference and compares the first chunk across schedules. `check_reference` runs just the committed schedule. Use `runner.generate(noise, condition=condition)` for one generation. Run `python examples/custom_model.py` from the repository root for a CPU check.

`sample_step` returns `(clean, next_input)` or a final clean tensor on the last step. `update_history` returns the new chunk's KV or the entire visible prefix with that chunk appended. The scheduler selects versions, slices out the new chunk and reconstructs visible history. If the model requires a custom conversion, pass callbacks `denoise_fn(model, x, ctx)` and `encode_fn(model, clean, ctx)`. Use the `ctx.cache` provided separately to each call. `ctx.condition` carries request inputs. `ctx.frame_start` and `ctx.history_start` are absolute latent frame indices. `ctx.randn_like(x)` repeats the same draw for a given seed, chunk and step.

Import `KVCache` from `steprelay`. The default `cache=KVCache.pairs(dim=-2)` handles a tuple of per-layer `(k, v)` pairs. Use `KVCache.pair()` for a single unwrapped pair. Other presets include `KVCache.tensor(dim=1)`, `KVCache.layers(dim=2, keys=("k_vision", "v_vision"))` and `KVCache.preallocated(init_fn, tokens_per_frame=n)`. A preallocated writer updates layer buffers in place. Its allocator receives `(model, noise, condition)` once per generation and returns layer dictionaries containing equal-sized `k` and `v` buffers. Reserve room for the history and the current chunk.

## Run a model

For an existing SolarWM or minWM environment install `python -m pip install '.[run]'`. The launcher handles conditioning, worker startup and video export. The examples assume local upstream assets and a new output folder.

```sh
steprelay-run wan --base "$BASE" --checkpoint "$CHECKPOINT" --image first.png --prompt "A slow tracking shot." --gpus 4 --compare --out run
steprelay-run hunyuan --base "$HY_BASE" --checkpoint "$DMD" --image first.png --prompt "A slow tracking shot." --gpus 4 --compare --out hy-run
```

Use `steprelay-run wan --dry-run` to inspect the default `--gpus auto` plan. For four steps at offset 0, the launcher uses up to four visible GPUs. Two or three GPUs share adjacent steps. One GPU checks the schedule without pipeline speedup and may be slower than serial decoding. Set `CUDA_VISIBLE_DEVICES` on shared hosts. Use `--benchmark` for a paired denoising speed comparison on your hardware. `--compare` adds paired standard latents and video. The Python equivalent is `steprelay.generate("wan", base=base, checkpoint=student, image="first.png", prompt=prompt, gpus=4, compare=True, out="run")`. Both paths expect the same upstream assets. The independent `seam-metrics` package can score that directory using `seam-eval --run run`.

Add `--preflight` to either full command to check GPU count, modules and asset paths before loading weights. The check prints the plan without launching workers or creating the output directory. `steprelay-run --version` prints the installed version, also recorded in `run.json`.

Wan defaults to `--wan-optimizations auto`. Supported NVIDIA BF16 runs reuse unchanged KV entries, keep cache indices on the CPU and share camera and position calculations across layers. The default uses PyTorch for RoPE and caches the rotary grid. The explicit `torch` setting uses the same path. Use `--wan-optimizations off` to disable these optimizations. `--benchmark` applies the same settings to both schedules. Add `--stock-reference` to disable the optimizations only on the fully committed single-GPU reference. The latter comparison includes gains from faster model forwards.

## Bind a loaded model

```python
from steprelay import accelerate

# Choose the call matching your upstream object.
z = accelerate(wan_runtime).generate(
    noise, condition=condition, camera=camera, first_latent=first_latent, seed=42
)
z = accelerate(hunyuan_model).generate(noise, batch=batch)
```

Each binding returns BTCHW latents and keeps model placement with the caller. The supported recipes are SolarWM Wan2.2-5B Stage 2 and minWM Action2V DMD. SolarWM-H3 uses its native rollout and the separate `SolarH3()` callback. Import `compare_h3` from `steprelay.adapters` for matched H3 rollouts.

## Execution

```python
from steprelay import StepRelay, accelerate

plan = StepRelay(steps=4)
print([plan.read(s) for s in range(4)])  # [0, 1, 2, 3]
print(plan.wait)  # 2 forward passes
print(len(list(plan.plan(7))))  # 17 ideal slots
```

`accelerate(adapter, offset=0).generate(noise)` returns a tensor in the input BTCHW layout. Local execution simulates the dependency graph. It can cost more than ordinary serial decoding. `offset` sets the earliest preceding prediction, ranging from 0 through `steps - 1`. With four steps, offset 1 reads versions 1,1,2,3. Offset 3 uses finalized history at all steps and provides the serial reference when run locally. Verify that this reference matches the native sampler, including its noise draws.

For parallel execution, launch one process per GPU using `torchrun` with up to one GPU per denoising step. Each process selects its own CUDA device, loads an identical replica and initializes the default process group. Pass `distributed=True` to `accelerate` on every rank. Use the same noise, conditioning, seed and options on every process. Only the last rank collects all clean chunks, then it broadcasts the assembled result to the other ranks. Write files on rank zero only. The adapter owns mutable caches, so run one generation at a time per adapter.

## Adapter contract

Each instance describes one request. Implement the following attributes and operations.

| Member | Contract |
| --- | --- |
| `steps` | Positive number of denoising steps |
| `chunk_size` | Positive number of latent frames in each chunk |
| `window` | Maximum number of preceding chunks in history, or `None` for all |
| `prepare(noise)` | Reset all request-local state. Inputs have shape [B,T,C,H,W] |
| `denoise(x, chunk, step, history)` | Return `Prediction(clean, next_input)`. The last step may omit `next_input` |
| `encode(clean, chunk, step, history)` | Re-run clean context encoding. Return one independent KV tensor for this chunk |

**History** is a tuple of immutable KV tensors in chronological order. At denoising step s the immediate predecessor supplies version max(s, offset). Older chunks supply the latest ready version. Re-encoding runs in the following slot and can see a fresher version. Never append noisy keys to persistent clean history. Low-level adapters must return predictions and snapshots that stay valid across subsequent calls. Copy views backed by mutable storage. The callback adapter handles these copies automatically.

**Tensor contract.** All chunks have equal shape and a floating dtype. Predictions preserve latent shape, device and dtype. KV snapshots have a fixed nonempty shape with up to 12 axes on the latent device. Choose one KV dtype per request across all ranks (FP16, BF16, FP32 or FP64). For example, an FP32 sampler can send BF16 KV directly. A single tensor can pack layers, keys and values. Generate stochastic innovations from the chunk and step indices so execution order does not affect samples.

**Integration checks.** Compare matched noise and conditioning between local and distributed generation. Verify first-chunk agreement, tail handling, offsets, and a sequence longer than the model's cache. A variable first block, attention sinks, heterogeneous cache layouts and mixed sequence/pipeline process groups require custom handling. Models that jointly denoise all frames need a causal history interface before this scheduler can be used.

## License

Apache-2.0. The distribution includes the license text. External models, weights and datasets retain their own terms.
