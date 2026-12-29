"""Convert common model KV layouts to immutable per-chunk tensors and back."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

_KV_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True)
class KVCache:
    """Describe the layout seen by denoise_step and encode_clean.

    dim indexes tokens in one key/value tensor, before packing layers. Dynamic
    writers can return the new chunk alone or the full visible prefix plus chunk.
    """

    kind: str = "pairs"
    dim: int = -2
    keys: Tuple[str, str] = ("k", "v")
    init_fn: Optional[Callable] = None
    tokens_per_frame: Optional[int] = None

    @classmethod
    def pairs(cls, *, dim=-2):
        """Tuple of (key, value) pairs, one pair per layer. Initially None."""
        return cls("pairs", dim)

    @classmethod
    def pair(cls, *, dim=-2):
        """One (key, value) tuple without a layer wrapper. Initially None."""
        return cls("pair", dim)

    @classmethod
    def tensor(cls, *, dim=1):
        """Single tensor containing the context. Initially None."""
        return cls("tensor", dim)

    @classmethod
    def layers(cls, *, dim=1, keys=("k", "v"), init_fn=None):
        """List of dictionaries. Optional init_fn supplies static fields per request."""
        return cls("layers", dim, keys, init_fn)

    @classmethod
    def preallocated(cls, init_fn, *, tokens_per_frame, dim=1, keys=("k", "v")):
        """Fixed buffers initialized once per request by init_fn(model, noise, condition)."""
        return cls("preallocated", dim, keys, init_fn, tokens_per_frame)

    def __post_init__(self):
        if self.kind not in ("pairs", "pair", "tensor", "layers", "preallocated"):
            raise ValueError(
                "choose KVCache.pairs(), pair(), tensor(), layers() or preallocated()"
            )
        if type(self.dim) is not int:
            raise ValueError("cache dim must be a token axis")
        if (
            not isinstance(self.keys, tuple)
            or len(self.keys) != 2
            or not all(isinstance(k, str) and k for k in self.keys)
            or self.keys[0] == self.keys[1]
        ):
            raise ValueError("keys must be two distinct names, e.g. ('k', 'v')")
        if self.init_fn is not None and (
            not callable(self.init_fn) or self.kind not in ("layers", "preallocated")
        ):
            raise ValueError("init_fn is a callable for layer dictionaries")
        if self.kind == "preallocated":
            if (
                self.init_fn is None
                or type(self.tokens_per_frame) is not int
                or self.tokens_per_frame < 1
            ):
                raise ValueError("preallocated KV needs init_fn and positive tokens_per_frame")
        elif self.tokens_per_frame is not None:
            raise ValueError("tokens_per_frame applies to preallocated KV only")

    def _check(self, x):
        if not isinstance(x, torch.Tensor) or not x.numel():
            raise ValueError("each KV entry must be a nonempty tensor")
        if not -x.ndim <= self.dim < x.ndim:
            raise ValueError(f"cache dim {self.dim} is invalid for shape {tuple(x.shape)}")

    def _entries(self, cache):
        if self.kind == "pair":
            if not isinstance(cache, (tuple, list)) or len(cache) != 2:
                raise ValueError("expected a single (key, value) pair")
            yield from cache
            return
        if not isinstance(cache, (tuple, list)) or not cache:
            raise ValueError(f"expected a nonempty sequence of KV {self.kind}")
        for layer in cache:
            if self.kind == "pairs":
                if not isinstance(layer, (list, tuple)) or len(layer) != 2:
                    raise ValueError(
                        "expected (key, value) per layer in KVCache.pairs(). For just (key, value) use KVCache.pair()."
                    )
                yield from layer
            else:
                if not isinstance(layer, dict) or not all(k in layer for k in self.keys):
                    raise ValueError(f"expected a layer dictionary with keys {self.keys}")
                for key in self.keys:
                    yield layer[key]

    def initialize(self, model, noise, condition, chunk_size, window):
        if self.init_fn is None:
            return None
        base = self.init_fn(model, noise, condition)
        if (
            not isinstance(base, (tuple, list))
            or not base
            or not all(isinstance(d, dict) for d in base)
        ):
            raise ValueError("init_fn must return a nonempty list of layer dictionaries")
        if self.kind == "preallocated":
            frames = noise.size(1)
            if window is not None:
                frames = min(frames, (window + 1) * chunk_size)
            dtype = None
            for x in self._entries(base):
                self._check(x)
                if x.size(self.dim) < frames * self.tokens_per_frame:
                    raise ValueError(
                        "insufficient KV capacity for visible history and current chunk"
                    )
                if x.device != noise.device:
                    raise ValueError("preallocated KV must be on the latent device")
                if x.dtype not in _KV_DTYPES or (dtype is not None and x.dtype != dtype):
                    raise ValueError("preallocated KV must use one floating-point dtype")
                dtype = x.dtype
        return base

    def restore(self, history, base, chunk, chunk_size):
        """Build private working storage. A noisy forward may overwrite it."""
        if self.kind == "preallocated":
            n = chunk_size * self.tokens_per_frame
            for i, layer in enumerate(base):
                for key, end in (
                    ("global_end_index", chunk * n),
                    ("local_end_index", len(history) * n),
                ):
                    if key in layer:
                        if not isinstance(layer[key], torch.Tensor) or layer[key].numel() != 1:
                            raise ValueError(f"{key} must be a scalar tensor")
                        layer[key].fill_(end)
                # Never expose the previous noisy writer's scratch slot to the clean writer.
                for key in self.keys:
                    layer[key].narrow(self.dim, len(history) * n, n).zero_()
                for j, state in enumerate(history):
                    for q, key in enumerate(self.keys):
                        layer[key].narrow(self.dim, j * n, n).copy_(state[i, q])
            return base
        if self.kind == "tensor":
            return torch.cat(history, dim=self.dim) if history else None
        if not history:
            if self.kind in ("pairs", "pair"):
                return None
            # Request-wide metadata may be shared. Working K/V must be private.
            layers = [dict(layer) for layer in base or ()]
            for layer in layers:
                for key in self.keys:
                    if isinstance(layer.get(key), torch.Tensor):
                        layer[key] = layer[key].clone()
            return layers
        count = history[0].size(0)
        if base is not None and len(base) != count:
            raise ValueError("initialized KV layer count changed")
        layers = []
        for i in range(count):
            pair = tuple(
                torch.cat([state[i, q] for state in history], dim=self.dim) for q in range(2)
            )
            if self.kind == "pair":
                return pair
            if self.kind == "pairs":
                layers.append(pair)
            else:
                layer = dict(base[i]) if base is not None else {}
                layer.update(zip(self.keys, pair))
                layers.append(layer)
        return tuple(layers) if self.kind == "pairs" else layers

    def snapshot(self, cache, history, chunk_size):
        """Publish only this chunk. Never retain a mutable working-cache view."""
        single = self.kind == "tensor"
        values = [cache] if single else list(self._entries(cache))
        for value in values:
            self._check(value)
        first = values[0]
        if any(
            v.shape != first.shape or v.dtype != first.dtype or v.device != first.device
            for v in values
        ):
            raise ValueError("all K/V layers must have the same shape, dtype and device")
        if self.kind == "preallocated":
            n = chunk_size * self.tokens_per_frame
            start = len(history) * n
        else:
            length = first.size(self.dim)
            n = length
            if history:
                previous = history[-1] if single else history[-1][0, 0]
                n = previous.size(self.dim)
                if length not in (n, (len(history) + 1) * n):
                    raise ValueError(
                        f"encode must return one chunk ({n} tokens) or history plus that chunk ({(len(history) + 1) * n} tokens). Check cache dim."
                    )
            start = length - n
        views = [x.narrow(self.dim, start, n) for x in values]
        if single:
            return views[0].clone(memory_format=torch.contiguous_format)
        return torch.stack(views).unflatten(0, (len(views) // 2, 2))
