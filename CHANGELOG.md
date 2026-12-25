# Release notes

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
