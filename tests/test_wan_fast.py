"""Regression tests for the optional Wan inference path."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from steprelay.adapters.common import install
from steprelay.adapters.wan_fast import _patch, resolve_mode
from steprelay.cli import main


def test_patch_scope_and_versions():
    calls = []

    def prepare(**kwargs):
        calls.append(kwargs)
        return object()

    def rope(*args):
        return "upstream"

    camera = SimpleNamespace(_prepare_apply_fns_all_dim=prepare)
    model = SimpleNamespace(echorope_apply=rope)
    kwargs = dict(viewmats=torch.ones(1, 2, 4, 4), Ks=None, head_dim=128, patches_x=None)
    with pytest.raises(RuntimeError, match="injected"), _patch(model, camera):
        cached = camera._prepare_apply_fns_all_dim
        original = cached(**kwargs)
        assert original is cached(**kwargs)
        with ThreadPoolExecutor(1) as pool:
            assert original is not pool.submit(cached, **kwargs).result()
        kwargs["viewmats"].add_(1)
        assert original is not cached(**kwargs)
        kwargs["patches_x"] = 1
        assert cached(**kwargs) is not cached(**kwargs)
        assert len(calls) == 5
        raise RuntimeError("injected")
    assert camera._prepare_apply_fns_all_dim is prepare
    assert model.echorope_apply is rope


def test_rope_preserves_dtype_and_falls_back():
    model = SimpleNamespace(echorope_apply=lambda *args: "upstream")
    camera = SimpleNamespace(_prepare_apply_fns_all_dim=None)
    rng = torch.Generator().manual_seed(13)
    x = torch.randn((1, 6, 3, 128), generator=rng, dtype=torch.bfloat16)
    grid = torch.tensor([[3, 2, 1]])
    table = torch.randn((9, 64), generator=rng, dtype=torch.complex128)
    with _patch(model, camera):
        for start in (0, 1, 0):
            t, h, w = table.split((22, 21, 21), dim=1)
            phase = torch.stack(
                [torch.cat([t[i + start], h[j], w[0]]) for i in range(3) for j in range(2)]
            )
            values = torch.view_as_complex(x.double().reshape(1, 6, 3, 64, 2))
            expected = torch.view_as_real(values * phase[:, None, :]).flatten(-2).to(x.dtype)
            assert torch.equal(model.echorope_apply(x, grid, table, start), expected)
        assert model.echorope_apply(x.float(), grid, table) == "upstream"
        assert model.echorope_apply(x, grid, table, frame_indices=[0, 2, 3]) == "upstream"
        assert model.echorope_apply(x, grid, table, seq_offsets=[0]) == "upstream"


def test_incremental_cache_keeps_matching_slots_and_replaces_stale_versions():
    kv = [
        dict(
            global_end_index=torch.zeros(1, dtype=torch.long),
            local_end_index=torch.zeros(1, dtype=torch.long),
            k=torch.zeros((1, 6)),
            v=torch.zeros((1, 6)),
        )
    ]
    a, b, c, d = [torch.full((1, 2, 1, 2), float(i)) for i in range(4)]
    install(kv, (a, b, c), 6, 2)
    # A new slot for the same chunk may be a different immutable version.
    install(kv, (a, b, d), 6, 2, resident=(ref(a), ref(b), ref(c)))
    assert kv[0]["v"].tolist() == [[0, 0, 1, 1, 3, 3]]
    install(kv, (b, d, c), 8, 2, resident=(ref(a), ref(b), ref(d)))
    assert kv[0]["k"].tolist() == [[1, 1, 3, 3, 2, 2]]
    assert kv[0]["global_end_index"].item() == 8


def test_wan_auto_uses_cached_torch_on_supported_cuda(monkeypatch):
    upstream = SimpleNamespace(
        causal_model=SimpleNamespace(echorope_apply=lambda *args: None),
        camera_prope=SimpleNamespace(_prepare_apply_fns_all_dim=lambda **kwargs: None),
    )
    monkeypatch.setitem(sys.modules, "solar.backends.wan22.runtime.modeling", upstream)
    monkeypatch.setattr(torch.version, "hip", None)
    device = torch.device("cuda")
    for mode in ("auto", "torch"):
        assert resolve_mode(mode, device, torch.bfloat16) == "torch"
        assert resolve_mode(mode, device, torch.float32) == "off"
    monkeypatch.delattr(upstream.causal_model, "echorope_apply")
    assert resolve_mode("auto", device, torch.bfloat16) == "indices"


def test_unsupported_wan_modes():
    assert resolve_mode("auto", torch.device("cpu"), torch.bfloat16) == "off"
    assert resolve_mode("off", torch.device("cuda"), torch.bfloat16) == "off"
    with pytest.raises(ValueError, match="wan_optimizations"):
        resolve_mode("fast", torch.device("cpu"), torch.float32)
    with torch.inference_mode():
        assert resolve_mode("auto", torch.device("cuda"), torch.bfloat16) == "indices"


@pytest.mark.parametrize(
    "flags,candidate,standard",
    [
        ([], "auto", "auto"),
        (["--stock-reference"], "auto", "off"),
        (["--wan-optimizations", "off"], "off", "off"),
        (["--wan-optimizations", "torch"], "torch", "torch"),
    ],
)
def test_wan_benchmark_modes(flags, candidate, standard, capsys):
    main(["wan", "--benchmark", "--dry-run", *flags])
    data = json.loads(capsys.readouterr().out)
    assert data["wan_optimizations"] == {"candidate": candidate, "standard": standard}
    assert data["paired"]


def test_benchmark_modes_do_not_change_other_models():
    with pytest.raises(SystemExit):
        main(["hunyuan", "--benchmark", "--stock-reference", "--dry-run"])
    with pytest.raises(SystemExit):
        main(["wan", "--stock-reference", "--dry-run"])
