# Contributing

## Local checks

Run from a fresh checkout in an isolated Python environment. The CPU checks require no model assets.

```sh
python -m pip install './steprelay[run]' './seam_metrics[video,tensors]' pytest ruff
ruff check .
ruff format --check .
python -m pytest -q
python examples/custom_model.py --report review
```

For metric-only changes, install `'./seam_metrics[video,tensors]'` and `pytest`. Run `python -m pytest -q tests/test_metrics.py tests/test_formats.py tests/test_runs.py tests/test_review.py`. The optional PyTorch comparison skips when PyTorch is absent.

## Adding an adapter

Start with the [two-callback example](examples/custom_model.py) and the [adapter guide](docs/adapters.md). Keep model imports lazy so that existing users can run without the new model's dependencies.

- Document the tested upstream revision, checkpoint, cache layout, timestep convention, conditioning and parallel execution mode.
- Include a small CPU test for history reads and writes. If you tested real weights, report how you matched sampling noise and checked the fully committed reference and first chunk.
- State which comparisons you ran and any observed limitations. Distinguish history selection, distributed execution and measured speed.
- Keep weights, input data, videos, credentials and machine-specific paths out of patches and issue reports.

## Check the distributions

`python -m pip install build twine` installs the local build tools. From the checkout root, build both packages into a new artifact directory.

```sh
python -m build --outdir "$PWD/dist" ./steprelay
python -m build --outdir "$PWD/dist" ./seam_metrics
python -m twine check --strict dist/*
```

Install the wheels in clean environments before release. Use `python -m pytest -c /dev/null -q tests` on Linux or macOS to exercise the installed files without adding source paths. The CI jobs also check the standalone metric package with no PyTorch installation.

## Reporting a problem

Include the command or a minimal example, package and upstream versions, OS, PyTorch version, device count, tensor layouts and the first point where behavior diverges. For metric issues include the boundary indices and frame convention. Synthetic tensors are often enough to reproduce a problem.
