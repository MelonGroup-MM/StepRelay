import subprocess
import sys

import numpy as np
import pytest

from seam_metrics import evaluate


def test_no_torch_import():
    subprocess.run(
        [sys.executable, "-c", "import sys, seam_metrics; assert 'torch' not in sys.modules"],
        check=True,
    )


def test_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    save = pytest.importorskip("safetensors.torch").save_file
    path = str(tmp_path / "clip.safetensors")
    x = torch.randn(1, 9, 2, 16, 16, dtype=torch.bfloat16)
    save({"z": x, "base": x.clone() + 1}, path)
    a = evaluate(path, chunk_size=3, reference=path, reference_key="base")
    b = evaluate(x, chunk_size=3, reference=x + 1)
    np.testing.assert_allclose(a["changes"], b["changes"], rtol=0, atol=0)
    assert a["delta_R"] == b["delta_R"]
