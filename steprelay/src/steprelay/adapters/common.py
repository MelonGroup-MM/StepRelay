import torch


def innovation(x, seed, chunk, step, *, steps=4):
    # Independent of process count and execution order.
    g = torch.Generator(device=x.device).manual_seed(
        seed * 1009 + max(97, steps) * chunk + step + 1
    )
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g)


def install(cache, history, start, tokens, *, resident=()):
    """Rebuild the visible KV window from immutable snapshots, oldest first."""
    end = len(history) * tokens
    for layer in cache:
        layer["global_end_index"].fill_(start)
        layer["local_end_index"].fill_(end)
    for i, state in enumerate(history):
        # Identity of immutable snapshots avoids stale hits after allocator reuse.
        if i < len(resident) and resident[i]() is state:
            continue
        dest = slice(i * tokens, (i + 1) * tokens)
        for layer, kv in zip(cache, state):
            layer["k"][:, dest].copy_(kv[0])
            layer["v"][:, dest].copy_(kv[1])
    return end


def snapshot(cache, tokens, stop):
    return torch.stack(
        [layer[key][:, stop - tokens : stop] for layer in cache for key in ("k", "v")]
    ).unflatten(0, (len(cache), 2))
