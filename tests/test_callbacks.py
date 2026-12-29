"""Use independent reference loops and cache writers that mutate their inputs."""

import pytest
import torch

from steprelay import CallbackAdapter, KVCache, Prediction, StepContext, accelerate


def noise():
    return torch.arange(24, dtype=torch.float32).reshape(2, 6, 2, 1, 1)


class Model:
    def denoise_step(self, x, ctx):
        assert isinstance(ctx, StepContext)
        value = 0 if ctx.cache is None else ctx.cache[-1][1].mean(2).reshape(len(x), 1, 2, 1, 1)
        clean = x + ctx.step + value * 0.5 + ctx.condition
        return clean if ctx.is_last else (clean, clean * 0.75)

    def encode_clean(self, x, ctx):
        key = x.flatten(3).squeeze(-1).unsqueeze(1)
        # This model returns just the new blocks, in two layers.
        return ((key, -key), (key, key))


def test_two_bound_methods_and_reference():
    m = Model()
    x = noise()
    runner = accelerate(m, num_steps=3, chunk_size=2)
    expected = []
    for part in x.split(2, dim=1):
        value = torch.cat(expected, dim=1).mean(1, keepdim=True) if expected else 0
        for s in range(3):
            clean = part + s + value * 0.5 + 1
            part = clean * 0.75
        expected.append(clean)
    reference = torch.cat(expected, dim=1)
    runner.check_reference(x, reference, condition=1, rtol=0, atol=0)
    assert runner.schedule.offset == 0
    actual = runner.generate(x, condition=1)
    assert torch.equal(actual[:, :2], reference[:, :2])
    assert not torch.equal(actual[:, 2:], reference[:, 2:])
    assert not torch.equal(actual, runner.generate(x, condition=2))
    assert torch.equal(actual, runner.generate(x, condition=1))
    other = accelerate(
        model=m, denoise_fn=m.denoise_step, encode_fn=m.encode_clean, num_steps=3, chunk_size=2
    )
    assert torch.equal(actual, other.generate(x, condition=1))
    binding = CallbackAdapter(m, num_steps=3, chunk_size=2, condition=1)
    assert torch.equal(actual, accelerate(adapter=binding).generate(x))
    with pytest.raises(AssertionError, match="Native serial mismatch"):
        runner.check_reference(x, reference + 1, condition=1)
    with pytest.raises(ValueError, match="at least two"):
        runner.check_reference(x[:, :2], reference[:, :2], condition=1)


@pytest.mark.parametrize("kind", ["tensor", "pairs", "layers", "preallocated"])
@pytest.mark.parametrize("full", [True, False])
def test_packing_window_versions_and_noisy_writes(kind, full):
    # Multiple tokens per frame, batch size 2, two layers, only two chunks of history.
    model = object()
    reads = []
    allocated = []

    def init(obj, z, condition):
        assert obj is model and condition == 7
        allocated.append(True)
        return [
            dict(
                text=condition,
                key=z.new_zeros((2, 1, 6, 2)),
                value=z.new_zeros((2, 1, 6, 2)),
                local_end_index=torch.zeros(1),
                global_end_index=torch.zeros(1),
            )
            for _ in range(2)
        ]

    keys = ("key", "value")
    layout = {
        "tensor": KVCache.tensor(dim=2),
        "pairs": KVCache.pairs(),
        "layers": KVCache.layers(dim=2, keys=keys),
        "preallocated": KVCache.preallocated(init, tokens_per_frame=2, dim=2, keys=keys),
    }[kind]

    def unpack(ctx):
        c = ctx.cache
        if kind == "preallocated":
            assert c[0]["text"] == 7
            end = int(c[0]["local_end_index"])
            assert int(c[0]["global_end_index"]) == ctx.chunk * 2
            assert end == min(ctx.chunk, 2) * 2
            return c[1]["value"][:, :, :end] if end else None
        if kind == "tensor":
            return c
        if kind == "layers":
            return c[1]["value"] if c else None
        return c[1][1] if c else None

    def denoise(obj, x, ctx):
        assert obj is model
        assert ctx.frame_start == ctx.chunk and ctx.history_start == max(ctx.chunk - 2, 0)
        prev = unpack(ctx)
        if prev is not None:
            reads.append((ctx.chunk, ctx.step, prev[0, 0, ::2, 0].tolist()))
            prev.fill_(-100)
        return Prediction(x, x)

    def encode(obj, x, ctx):
        value = x.new_full((2, 1, 2, 2), 10 * ctx.chunk + ctx.step)
        prev = unpack(ctx)
        if prev is not None:
            assert torch.all(prev >= 0)
        if kind == "preallocated":
            for layer in ctx.cache:
                end = int(layer["local_end_index"])
                layer["key"][:, :, end : end + 2].copy_(-value)
                layer["value"][:, :, end : end + 2].copy_(value)
                layer["local_end_index"].add_(2)
            return
        if full and prev is not None:
            value = torch.cat((prev, value), dim=2)
        if kind == "tensor":
            return value
        if kind == "pairs":
            return ((value, -value), (-value, value))
        ctx.cache[:] = [dict(key=value, value=-value), dict(key=-value, value=value)]

    run = accelerate(
        model,
        denoise_fn=denoise,
        encode_fn=encode,
        num_steps=4,
        chunk_size=1,
        window=2,
        cache=layout,
    )
    x = noise()
    for _ in range(2):
        assert torch.equal(run.generate(x, condition=7), x)
    assert reads.count((2, 0, [2, 10])) == 2
    assert reads.count((4, 3, [23, 33])) == 2
    assert len(allocated) == (2 if kind == "preallocated" else 0)


def test_context_rng_is_rank_and_schedule_independent():
    class Stochastic:
        def denoise_step(self, x, ctx):
            return x, x + ctx.randn_like(x)

        def encode_clean(self, x, ctx):
            return x

    args = dict(num_steps=3, chunk_size=2, cache=KVCache.tensor())
    x = noise()
    rng = torch.random.get_rng_state()
    a = accelerate(Stochastic(), **args)
    b = accelerate(Stochastic(), offset=2, **args)
    z = a.generate(x, seed=17)
    assert torch.equal(z, b.generate(x, seed=17))
    assert not torch.equal(z, a.generate(x, seed=18))
    assert torch.equal(rng, torch.random.get_rng_state())


def test_layer_factory_keeps_static_fields_and_fresh_requests():
    calls = []

    def factory(model, z, cond):
        calls.append(cond)
        return [dict(text=cond)]

    def fn(model, x, ctx):
        assert ctx.cache[0]["text"] == ctx.condition
        return x, x

    def enc(model, x, ctx):
        ctx.cache[0].update(k=x, v=x)

    p = accelerate(
        object(),
        num_steps=2,
        chunk_size=1,
        cache=KVCache.layers(init_fn=factory),
        denoise_fn=fn,
        encode_fn=enc,
    )
    p.generate(noise(), condition=1)
    p.generate(noise(), condition=2)
    assert calls == [1, 2]


@pytest.mark.parametrize(
    "args,exc",
    [
        (dict(num_steps=0), "num_steps"),
        (dict(chunk_size=True), "chunk_size"),
        (dict(window=-1), "window"),
        (dict(cache="pairs"), "KVCache"),
        (dict(denoise_fn=1), "callable"),
    ],
)
def test_invalid_binding(args, exc):
    with pytest.raises((TypeError, ValueError), match=exc):
        accelerate(Model(), **{**dict(num_steps=2, chunk_size=2), **args})


def test_invalid_cache_shapes_and_callbacks():
    with pytest.raises(TypeError, match="denoise_step"):
        accelerate(object(), num_steps=2, chunk_size=2)
    with pytest.raises(ValueError, match="tokens_per_frame"):
        KVCache.preallocated(lambda: None, tokens_per_frame=0)

    def check(**options):
        return accelerate(Model(), num_steps=2, chunk_size=2, **options).generate(
            noise(), condition=1
        )

    with pytest.raises(TypeError, match="next_input"):
        check(denoise_fn=lambda m, x, c: x)
    with pytest.raises(TypeError, match="encode"):
        check(encode_fn=lambda m, x, c: None)
    with pytest.raises(ValueError, match="same shape"):
        check(encode_fn=lambda m, x, c: ((x, x[:, :1]),))
    with pytest.raises(ValueError, match="one chunk"):
        check(
            cache=KVCache.pairs(dim=1),
            denoise_fn=lambda m, x, c: (x, x),
            encode_fn=lambda m, x, c: ((x, x),) if not c.chunk else ((x[:, :1], x[:, :1]),),
        )
    with pytest.raises(ValueError, match="dim"):
        check(cache=KVCache.pairs(dim=5))


def test_working_layers_do_not_alias_initial_kv():
    source = [{"k": torch.ones(1, 1), "v": torch.ones(1, 1), "text": object()}]
    layer = KVCache.layers().restore((), source, 0, 1)[0]
    layer["k"].zero_()
    assert source[0]["k"].item() == 1
    assert layer["text"] is source[0]["text"]


def test_long_schedule_draws():
    template = dict(
        num_steps=100, chunk_size=1, seed=42, history_start=0, cache=None, condition=None
    )
    a = StepContext(chunk=0, step=97, **template)
    b = StepContext(chunk=1, step=0, **template)
    assert not torch.equal(a.randn_like(noise()), b.randn_like(noise()))


def test_model_declared_geometry_and_paired_inference():
    class Declared(Model):
        num_steps = 3
        chunk_size = 2

    model = Declared()
    runner = accelerate(model)
    z = noise()
    candidate, serial = runner.compare(z, condition=1, atol=0, rtol=0)
    assert torch.equal(candidate, runner.generate(z, condition=1))
    assert torch.equal(serial, accelerate(model, offset=2).generate(z, condition=1))
    assert torch.equal(serial[:, :2], candidate[:, :2]) and not torch.equal(serial, candidate)
    assert accelerate(model, chunk_size=1).chunk_size == 1
    with pytest.raises(ValueError, match="local"):
        accelerate(model, distributed=True).compare(z, condition=1)
    with pytest.raises(TypeError, match="boolean"):
        accelerate(model, distributed="False")


def test_pair_detects_state_leaks():
    class Stateful(Model):
        num_steps = 2
        chunk_size = 2
        counter = 0

        def denoise_step(self, x, ctx):
            self.counter += 1
            return x + self.counter, x

    with pytest.raises(AssertionError, match="First chunk"):
        accelerate(Stateful()).compare(noise())


def test_method_mapping_serial_validation_and_one_pair():
    from steprelay import bind_step

    class External:
        chunk_size = 2
        num_steps = 3

        def __init__(self):
            self.calls = 0

        def predict(self, x, index, *, prompt, past):
            self.calls += 1
            extra = past[0].mean(1, keepdim=True) if past is not None else 0
            y = x + index + prompt + extra
            return y, y / 2

        def commit(self, x, past):
            if past is not None:
                x = torch.cat((past[0], x), dim=1)
            return x, -x

    m = External()
    runner = accelerate(
        m,
        denoise_fn=bind_step(m.predict, "step", prompt="condition", past="cache"),
        encode_fn=bind_step(m.commit, "cache"),
        cache=KVCache.pair(dim=1),
    )
    z = noise()
    past = None
    parts = []
    for x in z.split(2, 1):
        for index in range(3):
            y, x = m.predict(x, index, prompt=3, past=past)
        past = m.commit(y, past)
        parts.append(y)
    native = torch.cat(parts, dim=1)
    m.calls = 0
    result, ref = runner.compare(z, condition=3, reference=native, atol=0, rtol=0)
    assert torch.equal(native, ref) and not torch.equal(ref, result)
    assert m.calls == 2 * 3 * 3
    m.calls = 0
    with pytest.raises(AssertionError, match="Native serial mismatch"):
        runner.compare(z, condition=3, reference=native + 1)
    assert m.calls == 3 * 3
    with pytest.raises(ValueError, match="StepContext"):
        bind_step(m.commit, "unknown")
    with pytest.raises(TypeError, match="argument mismatch"):
        bind_step(m.predict, "step", past="cache")
    with pytest.raises(TypeError, match="bound method"):
        bind_step(None)


def test_denoiser_can_reuse_both_output_buffers():
    class Reusing(Model):
        num_steps = 4
        chunk_size = 2

        def __init__(self):
            self.clean = torch.empty_like(noise()[:, :2])
            self.nxt = torch.empty_like(self.clean)

        def denoise_step(self, x, ctx):
            self.clean.copy_(x + 1)
            self.nxt.copy_(self.clean)
            return self.clean, self.nxt

    candidate, standard = accelerate(Reusing()).compare(noise())
    assert torch.equal(candidate, noise() + 4)
    assert torch.equal(standard, candidate)


@pytest.mark.parametrize("failure", ["candidate", "serial"])
def test_compare_rejects_nonfinite_later_chunks(failure):
    class Broken(Model):
        num_steps = 3
        chunk_size = 2

        def denoise_step(self, x, ctx):
            # On the second chunk, read step 0 (candidate) or step 2 (serial).
            if ctx.chunk == 1 and ctx.step == 0:
                if (ctx.cache[0][0].max() == 0) == (failure == "candidate"):
                    return x, x * float("nan")
            return x, x

        def encode_clean(self, clean, ctx):
            return torch.full_like(clean, ctx.step)

    runner = accelerate(Broken(), cache=KVCache.tensor())
    with pytest.raises(ValueError, match=f"non-finite.*{failure}"):
        runner.compare(noise())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_preallocated_scratch_slot_cannot_leak_across_calls(dtype):
    def init(model, z, condition):
        buf = z.new_full((2, 4), 9, dtype=dtype)
        return [dict(k=buf, v=buf.clone())]

    class Scratch:
        num_steps = 3
        chunk_size = 2

        def denoise_step(self, x, ctx):
            assert ctx.cache[0]["k"].dtype == dtype
            ctx.cache[0]["k"][:].fill_(7)
            return x, x

        def encode_clean(self, x, ctx):
            idx = ctx.frame_start - ctx.history_start
            assert ctx.cache[0]["k"][:, idx : idx + 2].count_nonzero() == 0
            if idx:
                assert torch.all(ctx.cache[0]["k"][:, :idx] == 1)
            ctx.cache[0]["k"][:, idx : idx + 2].add_(1)

    runner = accelerate(
        Scratch(), cache=KVCache.preallocated(init, tokens_per_frame=1), window=1
    )
    z = noise().repeat(1, 9, 1, 1, 1)
    assert torch.equal(runner.generate(z), z)
    assert torch.equal(runner.generate(z), z)


def test_new_cache_layout_errors_locate_first_failure():
    class OnePair(Model):
        num_steps = 3
        chunk_size = 2

        def encode_clean(self, x, ctx):
            return x, -x

    with pytest.raises(ValueError, match=r"chunk 0, step 0.*KVCache.pair\("):
        accelerate(OnePair()).generate(noise(), condition=0)
    with pytest.raises(ValueError, match="tail of 1"):
        accelerate(OnePair()).generate(noise()[:, :5], condition=0)
