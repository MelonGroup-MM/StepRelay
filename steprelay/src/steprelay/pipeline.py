"""Execute the same history plan locally or with one torchrun worker per device."""

from copy import copy
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import torch

from .schedule import StepRelay


@dataclass
class Prediction:
    clean: torch.Tensor
    next_input: Optional[torch.Tensor] = None


class Adapter(Protocol):
    steps: int
    chunk_size: int
    window: Optional[int]

    def prepare(self, noise: torch.Tensor) -> None:
        """Reset the model's caches for a new request."""
        ...

    def denoise(
        self, x: torch.Tensor, chunk: int, step: int, history: Sequence[torch.Tensor]
    ) -> Prediction: ...

    def encode(
        self, clean: torch.Tensor, chunk: int, step: int, history: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Return a self-contained, fixed-shape snapshot for this chunk only."""
        ...


class _Pairing:
    """Run matched local checks without changing the configured schedule."""

    def _serial(self, noise, inputs):
        if self.distributed:
            raise ValueError("use a local binding for reference checks and paired generation")
        if (
            not isinstance(noise, torch.Tensor)
            or noise.ndim != 5
            or noise.size(1) < 2 * self.chunk_size
        ):
            raise ValueError("use at least two chunks to test the model's history reads")
        serial = copy(self)
        serial.schedule = StepRelay(self.schedule.steps, self.schedule.steps - 1)
        standard = serial.generate(noise.clone(), **inputs)
        if not torch.isfinite(standard).all():
            raise ValueError("non-finite latents in the serial output")
        return standard

    def _checked_serial(self, noise, reference, rtol, atol, inputs):
        if (
            not isinstance(reference, torch.Tensor)
            or not isinstance(noise, torch.Tensor)
            or noise.shape != reference.shape
        ):
            raise ValueError("reference should be a BTCHW tensor with the same shape as noise")
        actual = self._serial(noise, inputs)
        torch.testing.assert_close(
            actual,
            reference.to(device=actual.device),
            rtol=rtol,
            atol=atol,
            msg=lambda details: (
                "Native serial mismatch. Check step mapping, noise draws, cache positions "
                "and clean encoding.\n" + details
            ),
        )

        return actual

    def check_reference(self, noise, reference, *, rtol=None, atol=None, **inputs):
        """Verify the committed schedule against a native serial tensor."""
        self._checked_serial(noise, reference, rtol, atol, inputs)

    def compare(self, noise, *, reference=None, rtol=None, atol=None, **inputs):
        """Check a native reference if available, then return the local pair."""
        if reference is None:
            standard = self._serial(noise, inputs)
        else:
            standard = self._checked_serial(noise, reference, rtol, atol, inputs)
        standard = standard.clone()
        candidate = self.generate(noise.clone(), **inputs)
        if not torch.isfinite(candidate).all():
            raise ValueError("non-finite latents in the candidate output")
        torch.testing.assert_close(
            candidate[:, : self.chunk_size],
            standard[:, : self.chunk_size],
            rtol=rtol,
            atol=atol,
            msg=lambda details: (
                "First chunk mismatch before any history reads. Check random draws and "
                "reset mutable state between calls.\n" + details
            ),
        )
        return candidate, standard


class Pipeline(_Pairing):
    def __init__(self, adapter: Adapter, *, offset: int = 0, distributed: bool = False):
        self.adapter = adapter
        self.chunk_size = adapter.chunk_size
        self.schedule = StepRelay(adapter.steps, offset)
        if type(distributed) is not bool:
            raise TypeError("distributed must be a boolean")
        self.distributed = distributed
        if type(adapter.chunk_size) is not int or adapter.chunk_size < 1:
            raise ValueError("invalid adapter chunk size")

    @torch.no_grad()
    def generate(self, noise: torch.Tensor) -> torch.Tensor:
        """Input and output are [batch, time, channels, height, width]."""
        a = self.adapter
        if (
            not isinstance(noise, torch.Tensor)
            or noise.ndim != 5
            or not noise.is_floating_point()
            or min(noise.shape) < 1
        ):
            raise ValueError("expected non-empty floating point BTCHW noise")
        chunks, tail = divmod(noise.size(1), a.chunk_size)
        if tail:
            raise ValueError(
                f"noise must contain an integral number of latent chunks. Received {noise.size(1)} frames "
                f"with chunk_size={self.chunk_size} and a tail of {tail}. Check BTCHW layout."
            )
        from .transport import Transport

        slots = list(self.schedule.plan(chunks, a.window))
        wire = Transport(slots, self.distributed, noise, a.chunk_size, self.schedule)
        a.prepare(noise)
        pending = {}
        outputs = []
        for tick, lanes in enumerate(slots):
            wire.receive(tick)
            for op in lanes:
                if op is None or not wire.owns(op.step):
                    continue
                j, s = op.chunk, op.step
                history = tuple(wire.cache[key] for key in op.reads)
                if op.encode:
                    snapshot = a.encode(pending.pop(s), j, s, history)
                    wire.publish((j, s), snapshot)
                    del snapshot
                else:
                    x = (
                        noise.narrow(1, j * a.chunk_size, a.chunk_size)
                        if s == 0
                        else wire.inputs.pop((j, s))
                    )
                    pred = a.denoise(x, j, s, history)
                    if not isinstance(pred, Prediction) or not isinstance(
                        pred.clean, torch.Tensor
                    ):
                        raise TypeError(
                            f"denoise must return Prediction with a clean tensor at chunk {j}, step {s}"
                        )
                    last = s == a.steps - 1
                    if last:
                        outputs.append(pred.clean)
                    if last or (s >= self.schedule.offset and j < chunks - 1):
                        pending[s] = pred.clean
                    if not last:
                        nxt = pred.next_input
                        if (
                            not isinstance(nxt, torch.Tensor)
                            or nxt.shape != x.shape
                            or nxt.device != x.device
                            or nxt.dtype != x.dtype
                        ):
                            raise ValueError(
                                f"next_input must preserve the latent shape, dtype and device at chunk {j}, step {s}. Expected {tuple(x.shape)}, {x.dtype} on {x.device}"
                            )
                        wire.inputs[j, s + 1] = nxt.contiguous()
                    if (
                        pred.clean.shape != x.shape
                        or pred.clean.dtype != x.dtype
                        or pred.clean.device != x.device
                    ):
                        raise ValueError(
                            f"clean must preserve the latent shape, dtype and device at chunk {j}, step {s}. Expected {tuple(x.shape)}, {x.dtype} on {x.device}"
                        )
                    del pred, x
                del history
            wire.retire(tick)
        return wire.collect(outputs)


def accelerate(
    model=None,
    *,
    denoise_fn=None,
    encode_fn=None,
    num_steps=None,
    chunk_size=None,
    cache=None,
    window=None,
    offset: int = 0,
    distributed: bool = False,
    adapter=None,
    wan_optimizations="auto",
):
    """Wrap a native model, an Adapter, or two model calls with automatic KV handling.

    Callback sizes default to model.num_steps and model.chunk_size. Functions receive
    (model, tensor, ctx), or define denoise_step and encode_clean on the model.
    The original adapter= keyword remains supported.
    """
    if adapter is not None:
        if model is not None:
            raise TypeError("pass either model or adapter")
        model = adapter
    if model is None:
        raise TypeError("provide a model or adapter")
    callbacks = callable(getattr(model, "denoise_step", None)) and callable(
        getattr(model, "encode_clean", None)
    )
    explicit = any(
        v is not None for v in (num_steps, chunk_size, denoise_fn, encode_fn, cache, window)
    )
    protocol = all(
        hasattr(model, attr)
        for attr in ("prepare", "denoise", "encode", "chunk_size", "window", "steps")
    )
    if wan_optimizations != "auto" and (explicit or callbacks or protocol):
        raise ValueError("wan_optimizations applies only to a native SolarWM Wan runtime")
    if explicit or (callbacks and not protocol):
        if num_steps is None:
            num_steps = getattr(model, "num_steps", None)
        if chunk_size is None:
            chunk_size = getattr(model, "chunk_size", None)
        from .callbacks import CallbackAdapter, CallbackPipeline

        binding = CallbackAdapter(
            model,
            num_steps=num_steps,
            chunk_size=chunk_size,
            denoise_fn=denoise_fn,
            encode_fn=encode_fn,
            cache=cache,
            window=window,
        )
        return CallbackPipeline(binding, offset=offset, distributed=distributed)
    if protocol:
        return Pipeline(model, offset=offset, distributed=distributed)
    from .native import NativePipeline

    return NativePipeline(
        model, offset=offset, distributed=distributed, wan_optimizations=wan_optimizations
    )
