"""Transfer each remote KV version once per consumer and retire it after last use."""

from collections import defaultdict

import torch
import torch.distributed as dist

from .cache import _KV_DTYPES


class Transport:
    def __init__(self, slots, distributed, noise, block, schedule):
        self.noise = noise
        self.schedule = schedule
        self.rank = None
        self.shape = None
        self.kv_dtype = None
        self.first_writes = {}
        self.writer_error = None
        self.block = block
        self.cache = {}
        self.inputs = {}
        self.transfers = defaultdict(list)
        self.expire = defaultdict(list)
        if distributed and not dist.is_initialized():
            raise RuntimeError("initialize torch.distributed with one process per device")
        workers = dist.get_world_size() if distributed else 1
        if distributed:
            self.rank = dist.get_rank()
            if noise.is_cuda and noise.device.index != torch.cuda.current_device():
                raise ValueError(
                    "call torch.cuda.set_device(local_rank) before constructing inputs"
                )
            # Warm up the process group with all ranks before using any P2P subsets.
            meta = torch.tensor(
                [
                    *noise.shape,
                    block,
                    torch.finfo(noise.dtype).bits,
                    int(noise.dtype == torch.bfloat16),
                    schedule.offset,
                    len(slots[-1]),
                    len(slots),
                    max(len(op.reads) for row in slots for op in row if op),
                ],
                device=noise.device,
            )
            world = [torch.empty_like(meta) for _ in range(workers)]
            dist.all_gather(world, meta)
            if not all(torch.equal(v, meta) for v in world):
                raise ValueError("incompatible latent geometry or schedules across ranks")

        # A rank with too few steps must join the metadata check before rejecting
        # its placement, otherwise peers with a different plan would block there.
        self.ranks = schedule.placement(workers)
        seen = set()
        last = {}
        for tick, row in enumerate(slots):
            for op in row:
                if op is None:
                    continue
                step = op.step
                dst = self.ranks[step]
                if (
                    distributed
                    and op.encode
                    and op.chunk == 0
                    and dst not in self.first_writes.values()
                ):
                    self.first_writes[tick] = dst
                if not op.encode and step and self.ranks[step - 1] != dst:
                    self.transfers[tick].append(
                        (self.ranks[step - 1], dst, True, (op.chunk, step))
                    )
                if op.encode and self.owns(step):
                    last[op.chunk, step] = tick
                for key in op.reads:
                    src = self.ranks[key[1]]
                    # Reuse a snapshot for all consumers on the same worker.
                    if src != dst and (key, dst) not in seen:
                        self.transfers[tick].append((src, dst, False, key))
                        seen.add((key, dst))
                        if self.rank == src:
                            last[key] = tick
                    if self.owns(step):
                        last[key] = tick
        for key, tick in last.items():
            self.expire[tick].append(key)

    def owns(self, step):
        return self.rank is None or self.rank == self.ranks[step]

    def _layout_error(self, state):
        if not isinstance(state, torch.Tensor) or state.dtype not in _KV_DTYPES:
            return "encoded KV must be a float16, bfloat16, float32 or float64 tensor"
        if state.device != self.noise.device:
            return "encoded KV must share the noise device"
        if state.ndim > 12 or not state.numel() or not state.ndim:
            return "expected a non-empty KV tensor with 1 to 12 dimensions"
        if self.shape is not None and tuple(state.shape) != self.shape:
            return f"encoded KV shape must be constant. Expected {self.shape}, got {tuple(state.shape)}"
        if self.kv_dtype is not None and state.dtype != self.kv_dtype:
            return f"encoded KV dtype must be constant. Expected {self.kv_dtype}, got {state.dtype}"
        return None

    def publish(self, key, state):
        error = self._layout_error(state)
        if error is not None:
            if self.rank is not None and self.rank in self.first_writes.values():
                # All ranks must finish the first-writer handshake before raising.
                self.writer_error = error
                return
            raise ValueError(f"{error} (chunk {key[0]}, step {key[1]})")
        self.cache[key] = state.contiguous()
        if self.shape is None:
            self.shape = tuple(state.shape)
            self.kv_dtype = state.dtype

    def receive(self, tick):
        ops = []
        keepalive = []
        for src, dst, is_x, key in self.transfers[tick]:
            bank = self.inputs if is_x else self.cache
            if self.rank == src:
                val = bank.pop(key) if is_x else bank[key]
                keepalive.append(val)
                ops.append(dist.P2POp(dist.isend, val, dst))
            elif self.rank == dst:
                shape = (
                    (self.noise.shape[0], self.block, *self.noise.shape[2:])
                    if is_x
                    else self.shape
                )
                dtype = self.noise.dtype if is_x else self.kv_dtype
                val = self.noise.new_empty(shape, dtype=dtype)
                bank[key] = val
                ops.append(dist.P2POp(dist.irecv, val, src))
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def retire(self, tick):
        if tick in self.first_writes:
            # The first writer establishes the wire layout. Every later writer
            # confirms it once, before a peer can request that worker's first KV.
            owner = self.first_writes.pop(tick)
            layout = torch.zeros(13, device=self.noise.device, dtype=torch.long)
            if self.rank == owner and self.writer_error is None:
                code = _KV_DTYPES.index(self.kv_dtype) + 1
                layout[: len(self.shape) + 1] = layout.new_tensor((code, *self.shape))
            dist.broadcast(layout, owner)
            code, *size = layout.tolist()
            if code == 0:
                detail = self.writer_error or "check cache shape, dtype and device on that rank"
                raise ValueError(f"incompatible encoded KV on rank {owner}. {detail}")
            self.kv_dtype = _KV_DTYPES[code - 1]
            self.shape = tuple(d for d in size if d)
        for key in self.expire[tick]:
            del self.cache[key]

    def collect(self, outputs):
        last = self.schedule.steps - 1
        out = (
            torch.cat(outputs, dim=1).contiguous()
            if self.owns(last)
            else self.noise.new_empty(self.noise.shape)
        )
        if self.rank is not None:
            dist.broadcast(out, self.ranks[last])
        return out
