"""Plan a slot for each forward pass. No dependence on model internals."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Op:
    chunk: int
    step: int
    encode: bool
    # Oldest to newest, each pair identifies a clean, re-encoded KV block.
    reads: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class StepRelay:
    steps: int = 4
    offset: int = 0

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if type(self.offset) is not int or not 0 <= self.offset < self.steps:
            raise ValueError("offset must be an integer in [0, steps)")

    @property
    def wait(self) -> int:
        return self.offset + 2

    def placement(self, workers: int) -> Tuple[int, ...]:
        """Map each denoising step to a worker, keeping adjacent steps together."""
        if type(workers) is not int or not 1 <= workers <= self.steps:
            raise ValueError(f"use 1 to {self.steps} workers for {self.steps} steps")
        # Keep the steps before the first refresh on worker zero when possible.
        first = min(
            self.steps - workers + 1,
            max(self.offset + 1, (self.steps + workers - 1) // workers),
        )
        ranks = [0] * first
        for rank in range(1, workers):
            remaining = workers - rank
            count = (self.steps - len(ranks) + remaining - 1) // remaining
            ranks.extend([rank] * count)
        return tuple(ranks)

    def recommended_workers(self, available: int) -> int:
        """A concurrency heuristic for equal-cost forwards, independent of GPU speed."""
        if type(available) is not int or available < 1:
            raise ValueError("at least one worker must be available")
        return min(available, self.steps - self.offset)

    def read(self, step: int, distance: int = 1, *, encode: bool = False) -> int:
        """Version of history read by a denoising pass or its commit."""
        if (
            type(distance) is not int
            or distance < 1
            or type(step) is not int
            or not 0 <= step < self.steps
        ):
            raise ValueError("step is zero-based and distance must be positive")
        if distance == 1 and not encode:
            version = max(step, self.offset)
        else:
            version = step + int(encode) + self.wait * distance - 2
        return min(self.steps - 1, version)

    def plan(self, chunks: int, window: Optional[int] = None):
        """Yield tuples indexed by denoising step, with None for idle slots."""
        if type(chunks) is not int or chunks < 1:
            raise ValueError("chunks must be a positive integer")
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("window counts positive, whole history chunks")
        for slot in range((chunks - 1) * self.wait + self.steps + 1):
            lane = []
            for step in range(self.steps):
                j, phase = divmod(slot - step, self.wait)
                final = step == self.steps - 1
                if (
                    not 0 <= j < chunks
                    or phase > 1
                    or (phase and (step < self.offset or (j == chunks - 1 and not final)))
                ):
                    lane.append(None)
                    continue
                start = 0 if window is None else max(0, j - window)
                reads = tuple(
                    (i, self.read(step, j - i, encode=bool(phase))) for i in range(start, j)
                )
                lane.append(Op(j, step, bool(phase), reads))
            yield tuple(lane)
