from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from steprelay import Prediction, accelerate, bind_step


class Tiny:
    steps = 4
    chunk_size = 2
    window = 3

    def prepare(self, noise):
        pass

    def denoise(self, x, chunk, step, history):
        y = x * 0.4 + step + sum(history) * 0.3
        return Prediction(y, y + 1)

    def encode(self, clean, chunk, step, history):
        return clean.mean(1, keepdim=True) + sum(history) * 0.01


class CausalPairs:
    def denoise_step(self, x, ctx):
        past = ctx.cache[0][0].mean() if ctx.cache is not None else 0
        clean = x * 0.5 + ctx.step + past * 0.25 + ctx.condition
        return clean, clean + ctx.randn_like(clean)

    def encode_clean(self, x, ctx):
        k = x.flatten(2).unsqueeze(1)
        if ctx.cache is not None:
            k = torch.cat([ctx.cache[0][0], k], dim=2)
        return ((k, k + 1),)


def _worker(rank, init, workers):
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=workers, timeout=timedelta(seconds=45)
    )
    try:
        for offset in range(4):
            for frames in [2, 4, 14]:
                z = torch.arange(2 * frames, dtype=torch.float32).reshape(2, frames, 1, 1, 1)
                serial = accelerate(Tiny(), offset=offset).generate(z)
                out = accelerate(Tiny(), offset=offset, distributed=True).generate(z)
                assert torch.equal(serial, out), (rank, offset, frames)
            opts = dict(num_steps=4, chunk_size=2, window=2, offset=offset)
            local = accelerate(CausalPairs(), **opts).generate(z, condition=3, seed=17)
            model = CausalPairs()
            parallel = accelerate(
                model,
                distributed=True,
                denoise_fn=bind_step(model.denoise_step, "ctx"),
                encode_fn=bind_step(model.encode_clean, "ctx"),
                **opts,
            ).generate(z, condition=3, seed=17)
            assert torch.equal(local, parallel), (rank, offset)
        # Catch configuration mismatches collectively before sending KV tensors.
        with pytest.raises(ValueError, match="incompatible latent geometry or schedules"):
            accelerate(Tiny(), distributed=True, offset=int(rank > 0)).generate(z)
        with pytest.raises(ValueError, match="incompatible latent geometry or schedules"):
            accelerate(Tiny(), distributed=True).generate(z if rank == 0 else z[:, :2])
        # A failed configuration check leaves the group usable for a new request.
        assert torch.equal(
            accelerate(Tiny(), distributed=True).generate(z), accelerate(Tiny()).generate(z)
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("workers", [2, 3, 4])
def test_worker_layouts(tmp_path, workers):
    mp.spawn(_worker, args=((tmp_path / "gloo").as_uri(), workers), nprocs=workers, join=True)
