# Connect a new causal video model

Use the Python API with an initialized model. Keep the checkpoint loader, text or camera conditioning, sampler and VAE in your own inference stack. Your model needs two operations: predict a clean chunk at one sampling step, and turn a clean prediction into the history the next chunk can read.

Run the [working CPU example](../examples/custom_model.py) without weights or a GPU.

```sh
python -m pip install ./steprelay
python examples/custom_model.py
```

## 1. Bind the two operations

The example model has `sample_step(x, step, prompt, past)` and `update_history(clean, past)`. Bind the input tensor first, followed by the names of the context fields that the method expects. For the first comparison, generate `native_latents` with your original serial sampler on the same inputs.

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

`bind_step` supplies the tensor automatically. Use `bind_step(model.sample_step, "step", prompt="condition", past="cache")` for keyword arguments. An unknown field or an argument mismatch with an inspectable signature fails at setup. Pass `"ctx"` to supply the entire `StepContext`.

If you need to transform arguments or outputs, pass a function with signature `denoise_fn(model, x, ctx)` or `encode_fn(model, clean, ctx)` instead. For example, to convert a step index to a sampler timestep, use `return model.sample_step(x, model.timesteps[ctx.step], ctx.condition, ctx.cache)` in the denoising callback. You can combine a callback with a bound method.

If the model already implements `denoise_step(x, ctx)` and `encode_clean(clean, ctx)` and declares integer `num_steps` and `chunk_size`, use `accelerate(model)`. Pass either size explicitly when missing or to override it. Specify `window` in chunks for bounded history. You can also pass bound methods of the same model. All paths use the same scheduler. There is no registration step.

**Denoise.** Map `ctx.step` to the upstream sampler's timestep. Convert a flow or velocity prediction to the clean estimate using that sampler. Return `(clean, next_input)` or `Prediction(clean, next_input)`. At the final step, return the model's final output tensor alone if convenient. Both tensors must retain the shape, dtype and device of `x`. The callback adapter snapshots them before the next model call, so you can return reusable output buffers.

**Encode.** Apply the same clean-history forward used by the native serial decoder, often at timestep zero. Use the cache passed to this call. Re-encoding can see newer history than denoising did. Return just the current chunk's clean KV or the visible history with the current chunk appended. The scheduler keeps an independent copy of the new chunk. Avoid publishing keys from the noisy forward.

The input and output shape is `[batch, latent_frames, channels, height, width]`. Use a floating-point tensor with a whole number of equal-size chunks. Treat the input latents, conditions and static metadata as read-only.

## 2. Match the cache layout

`dim` is the token axis of **one** key or value before the scheduler packs layers. Use `window=N` in `accelerate` to keep the last N complete history chunks. Omitting it keeps all previous chunks.

| Model's cache | Pass as `cache=` | Empty history |
| --- | --- | --- |
| One unwrapped `(key, value)` pair, each shaped `[B,H,T,D]` | `KVCache.pair()` | `None` |
| Tuple of per-layer `(key, value)` pairs, each shaped `[B,H,T,D]` | `KVCache.pairs()` by default | `None` |
| One packed tensor with time on axis 1 | `KVCache.tensor(dim=1)` | `None` |
| Layer dictionaries with separate vision tensors | `KVCache.layers(dim=2, keys=("k_vision", "v_vision"))` | Empty list or initialized layers |
| Fixed buffers written in place, each shaped `[B,T,H,D]` | `KVCache.preallocated(init_cache, tokens_per_frame=n)` | Initialized buffers with zero visible history |

Import `KVCache` from `steprelay`. Use `pair()` for `(key, value)` and `pairs()` for `((key, value),)`. Keep a fixed KV shape and dtype across layers, calls and workers. Each snapshot lives on the local latent device. It can use FP16, BF16, FP32 or FP64 independently of the latent precision. For example, an FP32 sampler can return BF16 keys and values without converting them. Only K and V travel between workers. Rebuild other fields locally or pass them as conditions.

For a dynamic cache, the first encoding determines how many tokens form one chunk. The API accepts that many tokens or the complete visible prefix plus that many. Provide the cache before any native eviction when returning a full prefix. If a model truncates the prefix itself, return just the newly written chunk.

### In-place cache writers

Here the optional third function calls the model's existing allocator once per generation. See the [in-place cache test](../tests/test_adapters.py) for a runnable example that overwrites noisy slots before publishing clean keys and values.

```python
from steprelay import KVCache


def init_cache(model, noise, condition):
    return model.allocate_kv_cache(noise.size(0), device=noise.device, dtype=noise.dtype)


layout = KVCache.preallocated(init_cache, tokens_per_frame=1560)
```

Pass `cache=layout` to `accelerate`. The allocator returns one dictionary per layer, with `k` and `v` buffers by default. If present, scalar tensor fields `global_end_index` and `local_end_index` are reset to the absolute and visible token counts before each forward. The current chunk slot is cleared before each forward so a noisy write cannot leak into clean history. Only attend to the valid prefix. Write the current chunk immediately after that prefix in every layer. The encoder may return `None` after updating the buffers. Allocate enough space for all visible history plus the current chunk. Ring buffers and built-in eviction need a layout-specific adapter.

For dynamic layer dictionaries, `KVCache.layers(init_fn=...)` can initialize request-specific fields such as text KV. Only the selected keys are versioned. Leave other fields immutable or manage them in the model.

## 3. Supply per-request inputs

| `StepContext` field | Meaning |
| --- | --- |
| `ctx.step`, `ctx.num_steps`, `ctx.is_last` | Zero-based step index, number of steps and final-step flag |
| `ctx.chunk`, `ctx.chunk_size` | Zero-based block index and number of latent frames per block |
| `ctx.frame_start`, `ctx.history_start` | Absolute first latent frame in the current chunk and in the visible history |
| `ctx.cache` | The working history selected for this specific forward |
| `ctx.condition` | The object supplied to `generate(condition=...)`, e.g. embeddings or a conditioning dictionary |
| `ctx.seed`, `ctx.randn_like(x)` | Seed and one reproducible draw for this chunk and step. Repeated calls with the same inputs repeat the draw |

Slice time-dependent conditioning from `ctx.frame_start` through `ctx.frame_start + ctx.chunk_size` (exclusive). Keep position IDs absolute when using a window. For stochastic samplers, match all intermediate noise draws by passing a precomputed noise bank in `condition` or using the same per-step generator in both decoders.

## 4. Verify before parallelizing

1. Generate native serial latents for at least two chunks. Match conditioning, initial noise, sampler settings and intermediate noise. Include a run longer than the cache window when applicable.
2. Run the local `compare` call above. It checks the fully committed output (`offset=num_steps-1`) against `native_latents` before generating the candidate. This reuses the standard pass. A mismatch raises an assertion. Set `rtol=0, atol=0` for exact equality. To verify the serial path alone, call `runner.check_reference(noise, native_latents, condition=condition, seed=42)`.
3. `compare` checks first-chunk agreement and rejects non-finite values anywhere in either output. Reset mutable model state and match random draws across calls. Later chunks may change as they read earlier predictions. For [temporal continuity](../seam_metrics/README.md), run `seam_metrics.evaluate_batch(candidate, reference=standard, chunk_size=runner.chunk_size)` on the returned tensors.
4. For parallel execution, use `runner.schedule.recommended_workers(available)` to choose a starting count and `runner.schedule.placement(workers)` to inspect the mapping. Launch one process and model replica per GPU, set the local CUDA device and initialize the default NCCL process group. Up to `num_steps` workers can share the steps. Pass `distributed=True` when binding on each rank. Use identical inputs and check that distributed output matches the local StepRelay result. The assembled latents are returned on every rank.

Try the [same example](../examples/custom_model.py) on two GPUs without downloading a checkpoint. It compares **every chunk** against local StepRelay at zero tolerance. Use `--nproc-per-node=3` or `4` to check other placements.

```sh
torchrun --standalone --nnodes=1 --node-rank=0 --nproc-per-node=2 examples/custom_model.py --distributed
```

For variable first blocks, attention sinks, heterogeneous layer shapes or custom cache eviction, use the [lower-level adapter protocol](../steprelay/README.md#adapter-contract) where possible. The generic transport still requires fixed-size chunk tensors and a uniform packed snapshot. An engine with its own parallel execution can use `StepRelay.plan` directly.
