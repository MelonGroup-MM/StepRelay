"""Convenience bindings for initialized upstream inference objects."""

import torch

from .adapters import Hunyuan, SolarWan
from .pipeline import Pipeline, _Pairing
from .schedule import StepRelay


def _has(obj, *fields):
    return all(hasattr(obj, name) for name in fields)


class NativePipeline(_Pairing):
    """Bind a loaded model once. Provide prompt/conditioning separately per request."""

    def __init__(self, model, *, offset=0, distributed=False, wan_optimizations="auto"):
        from .adapters.wan_fast import check_mode

        self.wan_optimizations = check_mode(wan_optimizations)
        if type(distributed) is not bool:
            raise TypeError("distributed must be a boolean")
        self.model = model
        self.distributed = distributed
        if _has(
            model,
            "student",
            "denoising_steps",
            "allocate_kv_cache",
            "allocate_crossattn_cache",
            "config",
        ):
            self.backend = "wan"
            steps = len(model.denoising_steps)
        elif type(model).__name__ == "ARHunyuanVideo_1_5_DiffusionTransformer":
            if wan_optimizations != "auto":
                raise ValueError("wan_optimizations applies only to SolarWM Wan")
            self.backend = "hunyuan"
            steps = 4
        else:
            raise TypeError(
                "Unsupported model. Pass a SolarWM Wan runtime or a minWM Hunyuan DMD model. "
                "For other models, supply a steprelay.Adapter or bind denoise_fn and "
                "encode_fn with num_steps and chunk_size."
            )
        self.schedule = StepRelay(steps, offset)

    @property
    def chunk_size(self):
        if self.backend == "wan":
            return int(self.model.config["model"]["num_frame_per_block"])
        return 4

    @torch.no_grad()
    def generate(
        self,
        noise,
        *,
        seed=42,
        condition=None,
        camera=None,
        first_latent=None,
        batch=None,
    ):
        """Generate BTCHW latents. The upstream model stays on its current device."""
        if self.backend == "wan":
            if batch is not None or any(x is None for x in (condition, camera, first_latent)):
                raise ValueError("SolarWM Wan requires condition, camera and first_latent")
            adapter = SolarWan(
                self.model,
                condition,
                camera,
                first_latent,
                seed=seed,
                wan_optimizations=self.wan_optimizations,
            )
        else:
            if batch is None or any(x is not None for x in (condition, camera, first_latent)):
                raise ValueError("minWM Hunyuan requires the prepared batch")
            from minwm.engine.inference.samplers import EulerSolver
            from minwm.modeling.hy15.adapter import HYAdapter

            if noise.dtype != torch.bfloat16 or not noise.is_cuda:
                raise ValueError("the minWM DMD recipe requires CUDA bfloat16 noise")
            hy = HYAdapter(task_type="i2v", text_len=1000, text_dim=3584, dtype="bfloat16")
            solver = EulerSolver.from_config({"num_inference_steps": 4, "shift": 5.0}, {}, {})
            batch = {
                k: (
                    v.to(device=noise.device, dtype=noise.dtype)
                    if k in ("viewmats", "Ks")
                    else v
                )
                for k, v in batch.items()
            }
            adapter = Hunyuan(self.model, hy, solver, batch)
            with torch.autocast("cuda", dtype=noise.dtype):
                return self._run(adapter, noise)
        return self._run(adapter, noise)

    def _run(self, adapter, noise):
        return Pipeline(
            adapter, offset=self.schedule.offset, distributed=self.distributed
        ).generate(noise)
