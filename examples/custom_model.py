"""Check two model callbacks on CPU or with torchrun on 2–4 GPUs."""

import argparse
import os

import torch
import torch.distributed as dist

from steprelay import accelerate, bind_step


class TinyVideoModel:
    """Stand-in for an existing model. Its own methods know nothing about StepRelay."""

    def sample_step(self, x, step, prompt, past):
        shift = 0 if past is None else past[0][1].mean(dim=2).view(len(x), 1, -1, 1, 1)
        clean = x * 0.75 + shift * 0.1 + prompt / (step + 1)
        return clean, clean * 0.9

    def update_history(self, clean, past):
        # A single layer with K and V shaped [batch, heads, tokens, channels].
        key = clean.mean(dim=(-1, -2)).unsqueeze(1)
        value = key.tanh()
        if past is not None:
            key = torch.cat((past[0][0], key), dim=2)
            value = torch.cat((past[0][1], value), dim=2)
        return ((key, value),)


def bind(model, *, offset=0, distributed=False):
    return accelerate(
        model,
        num_steps=4,
        chunk_size=3,
        denoise_fn=bind_step(model.sample_step, "step", "condition", "cache"),
        encode_fn=bind_step(model.update_history, "cache"),
        offset=offset,
        distributed=distributed,
    )


def serial_reference(model, noise, prompt):
    """Original fully committed decoder, independent of the scheduler."""
    past, outputs = None, []
    for chunk in noise.split(3, dim=1):
        x = chunk
        for step in range(4):
            clean, x = model.sample_step(x, step, prompt, past)
        past = model.update_history(clean, past)
        outputs.append(clean)
    return torch.cat(outputs, dim=1)


def run(args, parser):
    model = TinyVideoModel()
    noise = torch.randn(1, 12, 4, 8, 8, generator=torch.Generator().manual_seed(1234))
    if args.distributed:
        noise = noise.cuda()
        dist.broadcast(noise, src=0)
    prompt = 0.25
    expected = serial_reference(model, noise, prompt)
    runner = bind(model)
    candidate, standard = runner.compare(
        noise, reference=expected, condition=prompt, rtol=0, atol=0
    )
    if args.distributed:
        parallel = bind(model, distributed=True).generate(noise, condition=prompt)
        torch.testing.assert_close(parallel, candidate, rtol=0, atol=0)
        if dist.get_rank() != 0:
            return
        print(f"All chunks matched local StepRelay exactly on {dist.get_world_size()} GPUs.")
        candidate = parallel
    print(
        "Native serial reference and first chunk matched. Output shape", tuple(candidate.shape)
    )
    if args.report:
        try:
            from seam_metrics import evaluate_batch, write_report
        except ImportError as exc:
            parser.error(f"Install ./seam_metrics to request a report. {exc}")
        scores = evaluate_batch(candidate, reference=standard, chunk_size=runner.chunk_size)
        folder = write_report(scores, args.report)
        print("Synthetic example report", folder / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Check torchrun output against local StepRelay",
    )
    parser.add_argument(
        "--report", help="Write a seam report in a new directory (requires seam-metrics)"
    )
    args = parser.parse_args()
    if args.distributed:
        workers = int(os.environ.get("WORLD_SIZE", "1"))
        if not 2 <= workers <= 4 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != workers:
            parser.error(
                "Use 2–4 GPUs, e.g. torchrun --standalone --nnodes=1 --nproc-per-node=2 "
                "examples/custom_model.py --distributed"
            )
        if torch.cuda.device_count() < workers:
            parser.error(f"Need {workers} visible CUDA devices")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    try:
        run(args, parser)
    finally:
        if args.distributed:
            dist.destroy_process_group()
