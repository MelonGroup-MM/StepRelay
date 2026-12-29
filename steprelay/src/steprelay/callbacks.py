"""Bind two per-step model calls to the existing scheduler and transport."""

from copy import copy
from dataclasses import dataclass
from inspect import signature
from typing import Any

import torch

from .cache import KVCache
from .pipeline import Pipeline, Prediction


@dataclass(frozen=True)
class StepContext:
    """Coordinates and working cache for one denoising or clean encoding call."""

    chunk: int
    step: int
    num_steps: int
    chunk_size: int
    history_start: int
    cache: Any
    condition: Any
    seed: int

    @property
    def frame_start(self):
        """Absolute first latent frame of this chunk, even with a sliding window."""
        return self.chunk * self.chunk_size

    @property
    def is_last(self):
        return self.step == self.num_steps - 1

    def randn_like(self, x):
        """One reproducible noise draw per (seed, chunk, step), independent of rank."""
        from .adapters.common import innovation

        return innovation(x, self.seed, self.chunk, self.step, steps=self.num_steps)


def bind_step(fn, /, *fields, **keywords):
    """Map a bound method's arguments to StepContext fields once at setup.

    The current tensor is always first. For example,
    bind_step(model.sample_step, "step", prompt="condition", past="cache").
    """
    if not callable(fn):
        raise TypeError("bind_step needs a bound method or function taking a tensor first")
    allowed = set(StepContext.__dataclass_fields__) | {
        "frame_start",
        "history_start",
        "is_last",
        "ctx",
    }
    for name in (*fields, *keywords.values()):
        if not isinstance(name, str) or name not in allowed:
            raise ValueError(
                f"unknown StepContext field {name!r}. Choose from {sorted(allowed)}"
            )
    try:
        spec = signature(fn)
    except (ValueError, TypeError):
        # Some extension functions have no Python signature.
        pass
    else:
        try:
            spec.bind(object(), *fields, **keywords)
        except TypeError as err:
            raise TypeError(
                f"bind_step argument mismatch for {getattr(fn, '__name__', 'method')}{spec}. {err}"
            ) from err

    def call(model, tensor, ctx):
        def read(field):
            return ctx if field == "ctx" else getattr(ctx, field)

        return fn(
            tensor, *(read(k) for k in fields), **{arg: read(k) for arg, k in keywords.items()}
        )

    return call


def _callback(model, supplied, method):
    if supplied is None:
        fn = getattr(model, method, None)
        if not callable(fn):
            raise TypeError(
                f"provide {method}(x, ctx) on the model or pass both denoise_fn and encode_fn"
            )
        return fn
    if not callable(supplied):
        raise TypeError("denoise_fn and encode_fn must be callable")
    if getattr(supplied, "__self__", None) is model:
        return supplied
    return lambda x, ctx: supplied(model, x, ctx)


class CallbackAdapter:
    """Model binding with request-local working storage and automatic KV snapshots."""

    def __init__(
        self,
        model,
        *,
        num_steps,
        chunk_size,
        denoise_fn=None,
        encode_fn=None,
        window=None,
        cache=None,
        condition=None,
        seed=42,
    ):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError(
                "num_steps must be a positive integer. Set model.num_steps or pass num_steps to accelerate."
            )
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError(
                "chunk_size must be a positive number of latent frames. Set model.chunk_size or pass chunk_size to accelerate."
            )
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("window must be a positive number of chunks or None")
        if cache is not None and not isinstance(cache, KVCache):
            raise TypeError("use a KVCache layout such as KVCache.pairs()")
        self.model = model
        self.steps = num_steps
        self.chunk_size = chunk_size
        self.window = window
        self.layout = KVCache.pairs() if cache is None else cache
        self.condition = condition
        self.seed = seed
        self._denoise = _callback(model, denoise_fn, "denoise_step")
        self._encode = _callback(model, encode_fn, "encode_clean")

    def prepare(self, noise):
        if type(self.seed) is not int or not 0 <= self.seed < 2**53:
            raise ValueError("seed must be an integer between 0 and 2**53 - 1")
        self.base = self.layout.initialize(
            self.model, noise, self.condition, self.chunk_size, self.window
        )

    def _context(self, chunk, step, history):
        return StepContext(
            chunk=chunk,
            step=step,
            num_steps=self.steps,
            chunk_size=self.chunk_size,
            history_start=(chunk - len(history)) * self.chunk_size,
            cache=self.layout.restore(history, self.base, chunk, self.chunk_size),
            condition=self.condition,
            seed=self.seed,
        )

    def denoise(self, x, chunk, step, history):
        ctx = self._context(chunk, step, history)
        result = self._denoise(x, ctx)
        if isinstance(result, Prediction):
            pred = result
        elif isinstance(result, (tuple, list)) and len(result) == 2:
            pred = Prediction(*result)
        elif ctx.is_last and isinstance(result, torch.Tensor):
            pred = Prediction(result)
        else:
            raise TypeError(
                "denoise must return (clean, next_input) or Prediction. Only the last step may return clean alone."
            )
        if not isinstance(pred.clean, torch.Tensor) or (
            not ctx.is_last and not isinstance(pred.next_input, torch.Tensor)
        ):
            raise TypeError("denoise must provide tensors for clean and non-final next_input")
        # Compiled samplers may reuse output buffers on the next call. Both
        # predictions can outlive this invocation while other chunks advance.
        return Prediction(pred.clean.clone(), None if ctx.is_last else pred.next_input.clone())

    def encode(self, clean, chunk, step, history):
        ctx = self._context(chunk, step, history)
        result = self._encode(clean, ctx)
        if result is None:
            if self.layout.kind not in ("layers", "preallocated"):
                raise TypeError("encode must return the clean KV for this cache layout")
            result = ctx.cache
        try:
            return self.layout.snapshot(result, history, self.chunk_size)
        except (TypeError, ValueError) as exc:
            raise type(exc)(
                f"encode_clean at chunk {chunk}, step {step} ({self.layout.kind}, dim={self.layout.dim}). {exc}"
            ) from exc


class CallbackPipeline(Pipeline):
    """Reuse the binding across calls without retaining prompt or cache tensors."""

    def generate(self, noise, *, condition=None, seed=42):
        request = copy(self.adapter)
        request.condition = condition
        request.seed = seed
        return Pipeline(
            request, offset=self.schedule.offset, distributed=self.distributed
        ).generate(noise)
