"""Transfer each remote KV version once per consumer and retire it after last use."""

from collections import defaultdict

import torch
import torch.distributed as dist


class Transport:
    def __init__(self, slots, distributed, noise, block, schedule):
        self.noise = noise
        self.schedule = schedule
        self.rank = None
        self.shape = None
        self.block = block
        self.cache = {}
        self.inputs = {}
        self.transfers = defaultdict(list)
        self.expire = defaultdict(list)
        if distributed and not dist.is_initialized():
            raise RuntimeError("initialize torch.distributed with one process per device")
        workers = dist.get_world_size() if distributed else 1
        self.ranks = schedule.placement(workers)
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

        seen = set()
        last = {}
        for tick, row in enumerate(slots):
            for op in row:
                if op is None:
                    continue
                step = op.step
                dst = self.ranks[step]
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

    def publish(self, key, state):
        if state.device != self.noise.device or state.dtype != self.noise.dtype:
            raise ValueError("encoded KV must share noise dtype and device")
        if state.ndim > 12 or not state.numel() or not state.ndim:
            raise ValueError("expected a non-empty KV tensor with 1 to 12 dimensions")
        if self.shape is not None and tuple(state.shape) != self.shape:
            raise ValueError("encoded KV shape must be constant across chunks")
        self.cache[key] = state.contiguous()
        if self.shape is None:
            self.shape = tuple(state.shape)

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
                val = self.noise.new_empty(shape)
                bank[key] = val
                ops.append(dist.P2POp(dist.irecv, val, src))
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def retire(self, tick):
        if (
            self.rank is not None
            and self.noise.size(1) > self.block
            and tick == self.schedule.offset + 1
        ):
            # First full snapshot gives the wire geometry, no object deserialization.
            size = torch.zeros(12, device=self.noise.device, dtype=torch.long)
            owner = self.ranks[self.schedule.offset]
            if self.rank == owner:
                size[: len(self.shape)] = torch.tensor(self.shape, device=size.device)
            dist.broadcast(size, owner)
            self.shape = tuple(d for d in size.tolist() if d)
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
