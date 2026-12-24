"""Bridge the minWM Hunyuan 1.5 Action2V DMD vision and text caches."""

import torch

from ..cache import KVCache
from ..pipeline import Prediction


class Hunyuan:
    window = None
    layout = KVCache.layers(dim=2, keys=("k_vision", "v_vision"))

    def __init__(self, model, adapter, solver, batch, *, chunk_size=4, tokens_per_frame=None):
        self.model = model
        self.adapter = adapter
        self.solver = solver
        self.batch = batch
        self.chunk_size = chunk_size
        self.fsl = tokens_per_frame
        self.times = tuple(float(t) for t in solver.scheduler.timesteps)
        self.steps = len(self.times)

    def prepare(self, noise):
        size, frames, _, h, w = noise.shape
        self.tokens = self.fsl or h * w
        self.length = frames * self.tokens
        self.cond = self.adapter.conditioning(self.batch, size, noise.device)
        self.base = self.adapter.rollout_init_cache(
            self.model,
            batch_size=size,
            num_frames=frames,
            frame_seqlen=self.tokens,
            seq_len=self.length,
            dtype=noise.dtype,
            device=noise.device,
            cond=self.cond,
            use_prope_cache=True,
            use_local_window=True,
        )

    def _args(self, j, history):
        start = j * self.chunk_size
        end = start + self.chunk_size
        meta = dict(
            block_idx=j,
            f_start=start,
            f_end=end,
            frame_seqlen=self.tokens,
            seq_len=self.length,
            current_start=start * self.tokens,
            context_noise=0,
        )
        layers = self.layout.restore(history, self.base["kv_cache"], j, self.chunk_size)
        info = dict(cache=dict(self.base, kv_cache=layers), meta=meta, cond=self.cond)
        for key in ("viewmats", "Ks", "action"):
            data = self.batch.get(key)
            info[key] = None if data is None else data[:, start:end]
        return info

    def denoise(self, x, chunk, step, history):
        t = self.times[step]
        stamp = torch.full(x.shape[:2], t, dtype=x.dtype, device=x.device)
        flow = self.adapter.rollout_forward(
            self.model, noisy_block=x, timestep=stamp, **self._args(chunk, history)
        )
        exact_t = torch.full((stamp.numel(),), t, dtype=torch.float32, device=x.device)
        nx = (
            self.solver.euler_step(flow.flatten(0, 1), exact_t, x.flatten(0, 1))
            .unflatten(0, x.shape[:2])
            .to(x.dtype)
        )
        if step == self.steps - 1:
            return Prediction(nx)
        clean = self.solver.scheduler.predict_x0(x, flow, stamp).to(x.dtype)
        return Prediction(clean, nx)

    def encode(self, clean, chunk, step, history):
        args = self._args(chunk, history)
        self.adapter.rollout_refresh_cache(self.model, clean_block=clean, **args)
        layers = args["cache"]["kv_cache"]
        n = self.tokens * self.chunk_size
        if layers[0]["k_vision"].size(2) != (len(history) + 1) * n:
            raise ValueError("set tokens_per_frame to the patch-token count of this model")
        return self.layout.snapshot(layers, history, self.chunk_size)
