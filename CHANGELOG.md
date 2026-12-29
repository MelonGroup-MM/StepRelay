# Release notes

## StepRelay 1.0.0 and seam-metrics 1.0.0

Both packages now share a release number and remain independently installable. The public entry points for 1.x are the documented top-level Python imports and the `steprelay-run` and `seam-eval` commands. The SolarWM-H3 callback remains experimental.

- **Model integration.** Use a fixed FP16, BF16, FP32 or FP64 KV dtype independently of sampler precision. Callback outputs are copied before the model can reuse their buffers. The [existing example](examples/custom_model.py) can check all chunks on 2–4 GPUs with `--distributed`.
- **Generation.** Add `--preflight` to check paths, modules and visible GPUs. The built-in launcher pins workers to one node even when the cluster supplies multi-node defaults. Paired checks and the launcher reject non-finite latents beyond the first chunk.
- **Evaluation.** Paired summaries include the reference mean. JSON and CSV expose reference changes at boundaries and within chunks. Incomplete pairs and conflicting timing protocols now fail explicitly. The seam formulas are unchanged.
- **Upgrading.** Keep existing bindings and `steprelay.run.v1` manifests. If you select CSV fields by position, switch to column names to accommodate the appended fields. Use `--version` with either command to verify the install.

## StepRelay 0.8.2

- Wan now uses cached PyTorch rotary embeddings by default. We removed the fused Triton kernel after the cached path ran faster on all eight paired 81-frame inputs.
- Both `auto` and `torch` select the cached path on supported runtimes. The `off` setting still disables the Wan optimizations. Hunyuan and H3 are unchanged.

## StepRelay 0.8.1 and seam-metrics 0.6.1

These two packages can be installed separately. The scheduler needs PyTorch. The array metrics need NumPy.

- The CPU integration example now accepts `--report DIR`. It checks the native sampler, runs the paired schedules and writes an interactive boundary report.
- Wan and Hunyuan benchmarks save peak PyTorch allocation across workers and record the runtime versions. Reports show peak GiB and denoising frames per second alongside paired latency. Older manifests still work.
- The [model guide](docs/models.md) describes benchmark scope and upstream dependencies. [Validation](docs/validation.md) separates archived measurements from current checks.

### Scope

Single-GPU execution checks model integration. Overlap requires multiple workers. The SolarWM-H3 adapter retains upstream sequence parallelism. Peak ranking helps select clips for review and can miss visible regressions. No weights or sample videos are included.
