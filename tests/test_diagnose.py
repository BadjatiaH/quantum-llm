"""Diagnostics (scripts/diagnose.py): entanglement measure, Fourier surrogate of a trained
circuit, gradient-variance scan."""
import os
import sys

import pytest
import torch

from circuits import get_circuit


def test_meyer_wallach_reference_states():
    from scripts.diagnose import meyer_wallach
    product = torch.zeros(1, 4, dtype=torch.complex128)
    product[0, 0] = 1
    bell = torch.zeros(1, 4, dtype=torch.complex128)
    bell[0, 0] = bell[0, 3] = 2 ** -0.5
    assert meyer_wallach(product, 2).item() == pytest.approx(0.0, abs=1e-9)
    assert meyer_wallach(bell, 2).item() == pytest.approx(1.0, abs=1e-9)


def test_fourier_surrogate_reproduces_trained_circuit(tmp_path):
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root}
    runs = tmp_path / "runs"
    subprocess.run([sys.executable, "scripts/low_data_sweep.py", "--config", "configs/smoke_test.yaml",
                    "--set", "steps=20", "device=torch", f"output_dir={runs}", "--models", "quantum_head",
                    "--n-train", "32", "--seeds", "0", "--out", str(tmp_path / "s.csv")],
                   cwd=root, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, "scripts/diagnose.py", "run", str(runs / "quantum_head_n32_s0.json"),
                    "--out", str(tmp_path / "d.json")], cwd=root, env=env, check=True, capture_output=True)
    sur = json.load(open(tmp_path / "d.json", encoding="utf-8"))[0]["fourier_surrogate"]
    assert sur["oracle"]["r2_mean"] > 0.999 and sur["oracle"]["agreement_with_quantum"] > 0.99


def test_gradient_scan_averages_over_effective_parameters():
    """Dead parameters have zero gradient variance; averaging them in would lower the scan's
    level by the dead fraction (a third of qbnet's weights at one layer)."""
    from diagnose import grad_variance
    qnode, shapes = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1, "device": "torch"})
    torch.manual_seed(0)
    grads = []
    for _ in range(50):
        w = {k: (torch.rand(s) * 2 * torch.pi).requires_grad_() for k, s in sorted(shapes.items())}
        x = (torch.rand(3) * 2 - 1) * torch.pi
        grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(
            torch.stack(list(qnode(x, **w))).mean(), list(w.values()))]))
    var = torch.stack(grads).var(0)
    assert int((var < 1e-12).sum()) == 3                                      # one dead weight per qubit
    assert grad_variance("qbnet_circuit", 3, 1, 50) == pytest.approx(float(var[var > 1e-12].mean()), rel=1e-5)
