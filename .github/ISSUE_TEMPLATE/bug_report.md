---
name: Reproducible problem
about: Report an adapter, pipeline or scoring issue
---

**What happened and what did you expect?**

**Smallest reproducer**

Include the command or a short script. Synthetic inputs are welcome. Remove access tokens, private paths, images and model weights.

**Environment**

Include package versions, operating system and Python version. For model runs, add the checkpoint, source revision, PyTorch and CUDA versions, GPU count, offset and chosen optimization mode.

**First point of disagreement**

For generation, compare the native serial output, committed reference and first chunk. For metrics, include the layout, latent or decoded frame count and zero-based boundary indices.
