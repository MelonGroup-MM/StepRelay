import pytest
import torch

from steprelay import Prediction, StepRelay, accelerate


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("chunks", [1, 2, 8])
def test_causality(n, chunks):
    for m in range(n):
        schedule = StepRelay(n, m)
        slots = list(schedule.plan(chunks, window=4))
        assert len(slots) == n + 1 + (m + 2) * (chunks - 1)
        done = set()
        for slot in slots:
            for op in filter(None, slot):
                assert all((i, s, True) in done for i, s in op.reads)
                if op.encode:
                    assert (op.chunk, op.step, False) in done
                elif op.step:
                    assert (op.chunk, op.step - 1, False) in done
                if op.chunk and not op.encode:
                    assert op.reads[-1] == (op.chunk - 1, max(m, op.step))
                assert len(op.reads) == min(4, op.chunk)
            done.update((o.chunk, o.step, o.encode) for o in slot if o)
        assert len(done) == n * chunks + (n - m) * (chunks - 1) + 1


def test_paper_schedule():
    p = StepRelay()
    assert len(list(p.plan(7))) == 17
    assert [p.read(i, 2) for i in range(4)] == [2, 3, 3, 3]
    assert [p.read(i, encode=True) for i in range(4)] == [1, 2, 3, 3]
    assert len(list(StepRelay(4, 3).plan(7))) == 35
    delayed = StepRelay(4, 1)
    assert [delayed.read(i) for i in range(4)] == [1, 1, 2, 3]
    assert delayed.read(1, encode=True) == 3
    for m in (-1, 4, True, 1.5):
        with pytest.raises(ValueError):
            StepRelay(4, m)


class Audit:
    steps = 4
    chunk_size = 2
    window = 2

    def prepare(self, noise):
        self.trace = []

    def denoise(self, x, chunk, step, history):
        self.trace.append((chunk, step, [int(t.item()) for t in history]))
        return Prediction(x + step, x + 1)

    def encode(self, clean, chunk, step, history):
        return torch.tensor([10 * chunk + step], dtype=clean.dtype, device=clean.device)


def test_version_selection_and_reset():
    a = Audit()
    x = torch.zeros((1, 10, 1, 2, 2))
    p = accelerate(a)
    assert torch.equal(p.generate(x), x + 6)
    assert (2, 0, [2, 10]) in a.trace and (4, 3, [23, 33]) in a.trace
    p.generate(x[:, :2])
    assert len(a.trace) == 4 and not any(row[2] for row in a.trace)
    with pytest.raises(ValueError):
        p.generate(x[:, :3])
    with pytest.raises(RuntimeError, match="torch.distributed"):
        accelerate(a, distributed=True).generate(x)


def test_placement_is_total_and_contiguous():
    for n in range(1, 10):
        for offset in range(n):
            p = StepRelay(n, offset)
            for workers in range(1, n + 1):
                ranks = p.placement(workers)
                assert len(ranks) == n and sorted(set(ranks)) == list(range(workers))
                assert ranks == tuple(sorted(ranks))
            for invalid in [0, n + 1, True, 1.5]:
                with pytest.raises(ValueError, match="workers"):
                    p.placement(invalid)
