"""SolarWM Wan2.2-5B stage 2, fused PRoPE camera cache, no attention sink."""

from weakref import ref

import torch

from ..pipeline import Prediction
from .common import innovation, install, snapshot
from .wan_fast import check_mode, position_cache, resolve_mode


class SolarWan:
    def __init__(
        self, runtime, condition, camera, first_latent, *, seed=42, wan_optimizations="auto"
    ):
        self.optimizations = check_mode(wan_optimizations)
        self.mode = "off"
        self.resident = ()
        self.runtime = runtime
        self.condition = condition
        self.camera = camera
        self.first = first_latent
        self.seed = seed
        self.student = runtime.student
        self.times = tuple(float(t) for t in runtime.denoising_steps)
        self.steps = len(self.times)
        config = runtime.config["model"]
        self.chunk_size = int(config["num_frame_per_block"])
        self.fsl = int(config["frame_sequence_length"])
        self.tokens = self.chunk_size * self.fsl
        self.window, tail = divmod(int(config["local_attn_size"]), self.chunk_size)
        if tail or self.window < 1 or config.get("sink_size", 0) != 0:
            raise ValueError("SolarWan expects a positive whole-chunk window and sink_size=0")

    def prepare(self, noise):
        if self.first.shape != noise[:, :1].shape:
            raise ValueError("first_latent must have shape [B,1,C,H,W]")
        for key in ("viewmats", "K"):
            if self.camera[key].size(1) < noise.size(1) * self.fsl:
                raise ValueError("camera tensors must cover every latent token")
        args = dict(dtype=noise.dtype, device=noise.device)
        self.kv = self.runtime.allocate_kv_cache(noise.size(0), **args)
        self.mode = resolve_mode(self.optimizations, noise.device, noise.dtype)
        self.resident = ()
        if self.mode != "off":
            # The upstream cache indices drive Python control flow via .item().
            for layer in self.kv:
                for name in ("global_end_index", "local_end_index"):
                    layer[name] = torch.zeros_like(layer[name], device="cpu")
        self.cross = self.runtime.allocate_crossattn_cache(noise.size(0), **args)
        if self.kv[0]["k"].size(1) != self.window * self.tokens:
            raise ValueError("unexpected runtime KV capacity")

    def _pin(self, x, j):
        if j == 0:
            x = x.clone()
            x[:, :1] = self.first
        return x

    def _time(self, x, j, t):
        v = torch.full(x.shape[:2], t, dtype=torch.float32, device=x.device)
        if j == 0:
            v[:, 0] = 0
        return v

    def _forward(self, x, j, t, history, commit):
        start = j * self.tokens
        end = install(self.kv, history, start, self.tokens, resident=self.resident)
        if self.mode != "off":
            self.resident = tuple(ref(state) for state in history)
        camera = {}
        meta = self.kv[0]["_fused_prope_camera_metadata"]
        for name in ("viewmats", "K"):
            data = self.camera[name]
            meta[name][:, :end].copy_(data[:, start - end : start])
            camera[name] = data[:, start : start + self.tokens]
        with position_cache(self.mode):
            return self.student(
                x,
                self.condition,
                camera,
                t.repeat_interleave(self.fsl, dim=1),
                sequence_length=self.tokens,
                kv_cache=self.kv,
                crossattn_cache=self.cross,
                current_start=start,
                cache_start=0,
                cache_update_policy="commit_detached" if commit else "none",
            )

    def denoise(self, x, chunk, step, history):
        x = self._pin(x, chunk)
        # Match SolarWM's generation path. The network and x0 conversion see
        # the latent dtype, while the re-noising scheduler below uses FP32.
        t = self._time(x, chunk, self.times[step]).to(x.dtype)
        with torch.autocast(
            device_type=x.device.type,
            dtype=torch.bfloat16,
            enabled=x.is_cuda and x.dtype == torch.bfloat16,
        ):
            flow = self._forward(x, chunk, t, history, False)
            clean = self._pin(self.student.flow_to_x0(x, flow, t), chunk)
        if step + 1 == self.steps:
            return Prediction(clean)
        nt = self._time(x, chunk, self.times[step + 1])
        eps = innovation(clean, self.seed, chunk, step)
        nx = (
            self.student.scheduler.add_noise(
                clean.flatten(0, 1).float(), eps.flatten(0, 1).float(), nt.flatten()
            )
            .unflatten(0, x.shape[:2])
            .to(x.dtype)
        )
        return Prediction(clean, self._pin(nx, chunk))

    def encode(self, clean, chunk, step, history):
        with torch.autocast(
            device_type=clean.device.type,
            dtype=clean.dtype,
            enabled=clean.is_cuda and clean.dtype in (torch.float16, torch.bfloat16),
        ):
            t = self._time(clean, chunk, 0.0).to(clean.dtype)
            self._forward(clean, chunk, t, history, True)
        stop = min(chunk + 1, self.window) * self.tokens
        state = snapshot(self.kv, self.tokens, stop)
        if self.mode != "off":
            # A full window rolls left when the model commits the new clean KV.
            self.resident = (*self.resident, ref(state))[-self.window :]
        return state
