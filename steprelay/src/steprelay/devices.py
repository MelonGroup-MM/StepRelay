"""Resolve the GPU budget for the built-in four-step runners."""

from .schedule import StepRelay


def device_plan(model, *, gpus="auto", offset=0, visible_gpus=None):
    """Plan one request. An offline host can preview another machine's GPU count."""
    if model not in ("wan", "hunyuan"):
        raise ValueError("model must be wan or hunyuan")
    schedule = StepRelay(4, offset)
    if gpus != "auto" and (type(gpus) is not int or not 1 <= gpus <= 4):
        raise ValueError("gpus must be auto or 1..4. Use separate groups for extra GPUs.")
    if visible_gpus is None:
        import torch

        visible_gpus = torch.cuda.device_count()
    if type(visible_gpus) is not int or visible_gpus < 0:
        raise ValueError("visible_gpus must be a nonnegative integer")
    recommended = schedule.recommended_workers(visible_gpus or schedule.steps)
    workers = recommended if gpus == "auto" else gpus
    messages = []
    if visible_gpus < workers:
        messages.append(
            f"Plan only. Need {workers} visible CUDA devices, found {visible_gpus}."
        )
    if offset == 3:
        messages.append("Fully committed reference. No chunk overlap at this offset.")
    elif workers == 1:
        messages.append(
            "Single GPU simulates the schedule. No pipeline speedup. "
            "Re-encoding may make it slower than serial decoding."
        )
    elif workers < 4:
        messages.append(
            "Grouped steps share workers. Use --benchmark to check the benefit on this host."
        )
    if offset and workers > recommended:
        messages.append(
            f"Offset {offset} limits overlap. Try --gpus {recommended} to save devices."
        )
    if visible_gpus > workers:
        messages.append(
            f"Using the first {workers} visible devices. Additional GPUs can run independent requests."
        )
    return {
        "model": model,
        "gpus": workers,
        "visible_gpus": visible_gpus,
        "cuda_count_sufficient": visible_gpus >= workers,
        "recommended_gpus": recommended,
        "step_to_rank": list(schedule.placement(workers)),
        "pipeline_overlap": workers > 1 and offset < 3,
        "notes": messages,
    }
