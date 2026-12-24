from types import SimpleNamespace

import pytest
import torch
from steprelay.adapters import SolarH3, compare_h3

from steprelay import KVCache, accelerate


def test_preallocated_buffer_publishes_only_clean_slots():
    class Denoiser:
        def write(self, x, ctx):
            state = ctx.cache[0]
            start = ctx.frame_start
            for name in ("global_end_index", "local_end_index"):
                assert state[name].item() == start
                state[name].add_(1)
            for name in ("k", "v"):
                state[name][:, start] = x.flatten()

        def denoise_step(self, x, ctx):
            self.write(x, ctx)
            prediction = x + 1 + ctx.cache[0]["k"][:, : ctx.frame_start].sum()
            return prediction, prediction

        def encode_clean(self, clean, ctx):
            self.write(clean, ctx)

    def allocate(model, x, condition):
        return [
            dict(
                k=x.new_zeros(1, 3),
                v=x.new_zeros(1, 3),
                global_end_index=torch.zeros(1),
                local_end_index=torch.zeros(1),
            )
        ]

    def bind(offset):
        return accelerate(
            Denoiser(),
            num_steps=2,
            chunk_size=1,
            offset=offset,
            cache=KVCache.preallocated(allocate, tokens_per_frame=1),
        )

    x = torch.zeros(1, 2, 1, 1, 1)
    # Chunk zero ends at 2. The next chunk sees P0=1 and then P1=2.
    assert bind(0).generate(x).flatten().tolist() == [2, 5]
    assert bind(1).generate(x).flatten().tolist() == [2, 6]
    with pytest.raises(ValueError, match="capacity"):
        bind(0).generate(x.repeat(1, 2, 1, 1, 1))


def test_loaded_model_dispatch():
    wan = SimpleNamespace(
        student=object(),
        denoising_steps=range(4),
        config={},
        allocate_kv_cache=None,
        allocate_crossattn_cache=None,
    )
    hy = type("ARHunyuanVideo_1_5_DiffusionTransformer", (), {})()
    assert accelerate(wan).backend == "wan"
    assert accelerate(hy).backend == "hunyuan"
    with pytest.raises(ValueError, match="first_latent"):
        accelerate(wan).generate(None, batch={})
    with pytest.raises(ValueError, match="prepared batch"):
        accelerate(hy).generate(None, condition={})
    with pytest.raises(TypeError, match="denoise_fn"):
        accelerate(object())


def test_h3_uses_later_history_for_reencoding():
    reads = []

    def model(_, inputs, x, t, *, chunk_index, cache, commit_cache):
        history = cache.history(0, chunk_index)
        if history:
            reads.append((commit_cache, [int(k) for i, k, v in history]))
        if commit_cache:
            cache.commit(0, chunk_index, x, x)
        return x

    hook = SolarH3(forward=model)
    for j in range(3):
        for s in range(5):
            hook(
                None,
                None,
                torch.tensor(10 * j + s),
                0,
                chunk_index=j,
                cache=None,
                commit_cache=s == 4,
            )
    assert reads[:4] == [(False, [0]), (True, [1]), (False, [1]), (True, [2])]
    assert reads[8:10] == [(False, [2, 10]), (True, [3, 11])]
    with pytest.raises(ValueError, match="fresh"):
        hook(None, None, None, None, chunk_index=0, cache=None)


def test_h3_pair_replays_identical_draws(monkeypatch):
    import sys

    calls = []

    def rollout(**kwargs):
        hook = kwargs["inference_forward"]
        calls.append((hook, torch.randn(4, generator=kwargs["generator"])))
        x = kwargs["noise"]
        x[:, :, 5:] += hook.schedule.offset
        return SimpleNamespace(cache_target=x)

    upstream = SimpleNamespace(h3_student_forward=object(), h3_sgf_rollout=rollout)
    monkeypatch.setitem(sys.modules, "solar.backends.minimax_h3.sgf_rollout", upstream)
    x = torch.zeros(1, 2, 25, 1, 1)
    generator = torch.Generator().manual_seed(18)
    state = generator.get_state()
    candidate, standard = compare_h3(None, None, x, generator)
    assert [hook.schedule.offset for hook, _ in calls] == [3, 0]
    assert torch.equal(calls[0][1], calls[1][1])
    assert torch.equal(generator.get_state(), state)
    assert candidate.shape == standard.shape == (1, 2, 22, 1, 1)
    assert not candidate.any() and not x.any()
    assert (standard[:, :, 5:] == 3).all()
    with pytest.raises(ValueError, match="25 latent frames"):
        compare_h3(None, None, x[:, :, :22], generator)
