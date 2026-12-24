"""History hook for a full-length SolarWM-H3 SGF rollout, including sequence parallelism."""

import torch

from ..schedule import StepRelay


class SolarH3:
    """Supply one fresh instance as inference_forward to h3_sgf_rollout.

    This bridge keeps the upstream sampler and process groups. It changes
    history selection only. It does not parallelize denoising steps.
    """

    def __init__(self, *, offset=0, window=5, offload=True, forward=None):
        if forward is None:
            from solar.backends.minimax_h3.sgf_rollout import h3_student_forward

            forward = h3_student_forward
        if type(window) is not int or window < 1:
            raise ValueError("window must be positive")
        self.fn = forward
        self.schedule = StepRelay(4, offset)
        self.window = window
        self.offload = offload
        self.bank = {}
        self.chunk = 0
        self.step = 0
        self.encoding = False

    def _oldest(self, j):
        return max(0, j - self.window)

    def history(self, layer, chunk_index):
        output = []
        for i in range(self._oldest(chunk_index), chunk_index):
            stage = self.schedule.read(self.step, chunk_index - i, encode=self.encoding)
            k, v = self.bank[i, stage, layer]
            output.append(
                (i, k.to(self.device, non_blocking=True), v.to(self.device, non_blocking=True))
            )
        return output

    def commit(self, layer, chunk_index, key, value):
        tag = chunk_index, self.step, layer
        if not self.encoding or tag in self.bank:
            raise RuntimeError("unexpected H3 cache write")
        target = "cpu" if self.offload else self.device
        self.bank[tag] = tuple(
            t.detach().to(target, copy=True, non_blocking=True) for t in (key, value)
        )

    def __call__(self, model, inputs, x, t, *, chunk_index, cache, commit_cache=False):
        if chunk_index != self.chunk:
            raise ValueError("start a fresh SolarH3 instance at chunk zero")
        if commit_cache:
            if self.step != 4:
                raise ValueError("expected four denoising steps before commit")
            self.chunk += 1
            self.step = 0
            oldest = self._oldest(self.chunk)
            for tag in list(self.bank):
                i, version, _ = tag
                if i < oldest or version < self.schedule.read(0, self.chunk - i):
                    del self.bank[tag]
            return None
        if self.step >= 4:
            raise ValueError("missing final commit in H3 rollout")
        self.device = x.device
        clean = self.fn(
            model, inputs, x, t, chunk_index=chunk_index, cache=self, commit_cache=False
        )
        if self.step >= self.schedule.offset:
            self.encoding = True
            try:
                # Solar H3 uses 1.0 for clean context in the native flow convention.
                self.fn(
                    model,
                    inputs,
                    clean,
                    x.new_tensor(1.0),
                    chunk_index=chunk_index,
                    cache=self,
                    commit_cache=True,
                )
                if self.offload and x.is_cuda:
                    torch.cuda.current_stream(x.device).synchronize()
            finally:
                self.encoding = False
        self.step += 1
        return clean


@torch.inference_mode()
def compare_h3(student, inputs, noise, generator):
    """Run on every sequence-parallel rank. Return candidate and reference in BCTHW.

    This comparison uses the paper's 25-frame latent rollout and 22-frame evaluation
    prefix. The upstream script owns initialization, conditioning and the VAE.
    """
    from solar.backends.minimax_h3.sgf_rollout import h3_sgf_rollout

    if noise.ndim != 5 or noise.size(0) != 1 or noise.size(2) != 25:
        raise ValueError("expected one H3 sample with 25 latent frames in BCTHW layout")

    def run(offset):
        # Both samplers must start *after* the same conditioning and initial noise draws.
        rng = torch.Generator(device=generator.device).set_state(generator.get_state())
        rollout = h3_sgf_rollout(
            student=student,
            inputs=inputs,
            noise=noise.clone(),
            exit_index=3,
            generator=rng,
            video_shift=12.0,
            inference_full_length=True,
            output_device="cpu",
            inference_forward=SolarH3(offset=offset, offload=True),
        )
        return rollout.cache_target[:, :, :22].contiguous()

    standard = run(3)
    candidate = run(0)
    torch.testing.assert_close(candidate[:, :, :5], standard[:, :, :5])
    return candidate, standard
