"""Circuits and simulators: batching, the built-in torch simulator against PennyLane,
entanglement facts, effective parameters, shots and parameter-shift paths."""
import pytest
import torch

from circuits import CIRCUIT_REGISTRY, get_circuit
from models import count_parameters, get_model
from helpers import DEC, ENC, circuit_outputs


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_circuit_batched_output(name):
    qnode, shapes = get_circuit({"circuit": name, "n_qubits": 4, "n_layers": 2})
    weights = {k: torch.zeros(s) for k, s in shapes.items()}
    out = qnode(torch.rand(5, 4), **weights)
    out = torch.stack(list(out), dim=-1)
    assert out.shape == (5, 4)
    assert out.abs().max() <= 1.0 + 1e-6


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_no_entangle_outputs_are_independent(name):
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2, "entangle": False}
    _, shapes = get_circuit(cfg)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(50, 4) * 2 - 1) * torch.pi
    X2 = X.clone()
    X2[:, 1:] = 0.3
    assert torch.allclose(circuit_outputs(cfg, X, w)[:, 0], circuit_outputs(cfg, X2, w)[:, 0], atol=1e-6)


def test_qufex_one_layer_entanglers_do_not_affect_z_readout():
    """CZ commutes with Z, so a CZ ring right before the measurement is invisible."""
    cfg = {"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 1}
    _, shapes = get_circuit(cfg)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(50, 4) * 2 - 1) * torch.pi
    assert torch.allclose(circuit_outputs(cfg, X, w), circuit_outputs({**cfg, "entangle": False}, X, w), atol=1e-6)


@pytest.mark.parametrize("name,layers,entangle,expected", [
    ("qufex_circuit", 1, True, False),   # its only CZ ring commutes with the readout
    ("qufex_circuit", 2, True, True),
    ("qufex_circuit", 2, False, False),
    ("qbnet_circuit", 1, True, True),
    ("reupload_circuit", 2, False, False),
])
def test_cross_terms_are_measured_from_the_outputs(name, layers, entangle, expected):
    """has_cross_terms decides whether RQ1 pairs a circuit with fourier_head or fourier_sep_head."""
    from circuits import has_cross_terms
    assert has_cross_terms({"circuit": name, "n_qubits": 4, "n_layers": layers, "entangle": entangle}) is expected


def test_two_layer_qufex_starts_unentangled():
    """Each layer ends with a CZ ring and CZ·CZ = I: with zero rotations between them the two
    rings cancel, so the circuit's states are product states (the README's third circuit fact);
    random weights entangle them."""
    from diagnose import meyer_wallach
    torch.manual_seed(0)
    cfg = {"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 2, "device": "torch"}
    qnode, shapes = get_circuit(cfg, measure="state")
    x = (torch.rand(20, 4, dtype=torch.float64) * 2 - 1) * torch.pi
    zero = {k: torch.zeros(s, dtype=torch.float64) for k, s in shapes.items()}
    rand = {k: torch.rand(s, dtype=torch.float64) * 6.28 for k, s in shapes.items()}
    assert meyer_wallach(qnode(x, **zero), 4).max() < 1e-12
    assert meyer_wallach(qnode(x, **rand), 4).mean() > 0.3


def test_two_qubit_qufex_still_entangles():
    torch.manual_seed(0)
    _, shapes = get_circuit({"circuit": "qufex_circuit", "n_qubits": 2, "n_layers": 2, "device": "torch"})
    w = {k: torch.rand(s) * 6 for k, s in sorted(shapes.items())}
    x = torch.rand(5, 2) * 3
    out = [torch.stack(get_circuit({"circuit": "qufex_circuit", "n_qubits": 2, "n_layers": 2, "entangle": e,
                                    "device": "torch"})[0](x, **w), -1) for e in (True, False)]
    assert not torch.allclose(out[0], out[1], atol=1e-4)


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
@pytest.mark.parametrize("entangle", [True, False])
def test_torch_sim_matches_pennylane(name, entangle):
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2, "entangle": entangle}
    pl, shapes = get_circuit(cfg)
    ts, _ = get_circuit({**cfg, "device": "torch"})
    torch.manual_seed(1)
    w = {k: (torch.rand(s, dtype=torch.float64) * 6.28).requires_grad_() for k, s in shapes.items()}
    X = (torch.rand(9, 4, dtype=torch.float64) * 2 - 1) * torch.pi
    a, b = torch.stack(list(pl(X, **w)), -1), torch.stack(list(ts(X, **w)), -1)
    assert torch.allclose(a, b, atol=1e-10)
    ga = torch.autograd.grad(a.sum(), list(w.values()))
    gb = torch.autograd.grad(b.sum(), list(w.values()))
    assert all(torch.allclose(x, y, atol=1e-10) for x, y in zip(ga, gb))
    sa = get_circuit(cfg, measure="state")[0](X, **w)
    sb = get_circuit({**cfg, "device": "torch"}, measure="state")[0](X, **w)
    assert torch.allclose(sa, sb.to(sa.dtype), atol=1e-10)


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
@pytest.mark.parametrize("entangle", [True, False])
def test_fast_torch_sim_matches_generic_path(name, entangle):
    """The fused fast path vs the gate-by-gate path: states, <Z> and all gradients."""
    from circuits.torch_sim import TorchQNode, compile_plan
    n, L = 4, 3
    ops, shapes = CIRCUIT_REGISTRY[name](n, L, entangle=entangle)
    assert compile_plan(ops, n, shapes) is not None                 # every library circuit is planned
    torch.manual_seed(0)
    x0 = (torch.rand(6, n, dtype=torch.float64) * 2 - 1) * torch.pi
    w0 = {k: torch.rand(s, dtype=torch.float64) * 6 for k, s in shapes.items()}
    res = []
    for fast in (True, False):
        x, w = x0.clone().requires_grad_(), {k: v.clone().requires_grad_() for k, v in w0.items()}
        state = TorchQNode(ops, n, measure="state", fast=fast)(x, **w)
        z = torch.stack(TorchQNode(ops, n, fast=fast)(x, **w), -1)
        (z * torch.arange(1, n + 1) + state.abs().sum()).sum().backward()
        res.append([state.detach(), z.detach(), x.grad] + [w[k].grad for k in sorted(w)])
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-10)
    single = TorchQNode(ops, n)(x0[0], **w0)                          # unbatched input
    assert torch.allclose(torch.stack(single), res[0][1][0], atol=1e-10)


def test_fast_gate_matrices_match_pennylane():
    import pennylane as qml
    from circuits.torch_sim import FAST_GATES, _gate_2x2
    torch.manual_seed(0)
    for name in FAST_GATES:
        gate = getattr(qml, name)
        p = [torch.rand(5, dtype=torch.float64) * 6 - 3 for _ in range(gate.num_params)]
        ours = _gate_2x2(name, p)
        for i in range(5):
            assert torch.allclose(ours[i], torch.as_tensor(qml.matrix(gate(*[t[i] for t in p], wires=0))), atol=1e-12)


def test_unplannable_circuit_falls_back_exactly():
    """An angle computed from the input (2x) cannot be planned; the generic path takes over."""
    import pennylane as qml
    from circuits.torch_sim import TorchQNode, compile_plan

    def ops(inputs, weights):
        for i in range(3):
            qml.RY(2 * inputs[..., i], wires=i)
            qml.RX(weights[i], wires=i)
        qml.CNOT(wires=[0, 1])
        qml.CRZ(weights[3], wires=[1, 2])  # parametrised two-qubit gate

    shapes = {"weights": (4,)}
    assert compile_plan(ops, 3, shapes) is None
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev, interface="torch")
    def ref(inputs, weights):
        ops(inputs, weights)
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))
    x, w = torch.rand(4, 3, dtype=torch.float64), torch.rand(4, dtype=torch.float64)
    assert torch.allclose(torch.stack(TorchQNode(ops, 3)(x, weights=w)), torch.stack(ref(x, w)), atol=1e-10)


@pytest.mark.parametrize("combined", [False, True])
def test_fast_torch_sim_plans_around_gates_it_has_no_formula_for(combined):
    """A parametrised two-qubit gate, a constant non-monomial two-qubit gate and a one-qubit
    gate without a formula, inside a planned circuit; with ``combined``, an angle made of
    two weights (w0 - w1), which must not be planned as a constant."""
    import pennylane as qml
    from circuits.torch_sim import TorchQNode, compile_plan

    def ops(inputs, weights):
        qml.RY(inputs[..., 0], wires=0)  # one group, three kinds of source
        qml.RY(weights[4], wires=1)
        qml.RY(inputs[..., 2], wires=2)
        qml.RZ(weights[0] - weights[1] if combined else weights[0], wires=0)
        qml.CRZ(weights[2], wires=[0, 1])
        qml.ECR(wires=[1, 2])
        qml.U2(inputs[..., 0], weights[3], wires=2)
        qml.SWAP(wires=[0, 2])
        qml.CNOT(wires=[2, 1])
        qml.S(wires=1)
        for i in range(3):  # constant angles, different per wire
            qml.RX(0.3 * (i + 1), wires=i)
        qml.CZ(wires=[0, 1])

    plan = compile_plan(ops, 3, {"weights": (5,)})
    if combined:
        assert plan is None
    else:
        assert plan is not None and {st[0] for st in plan.steps} == {"u1s", "mono", "op"}
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev, interface="torch")
    def ref(inputs, weights):
        ops(inputs, weights)
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(3))
    torch.manual_seed(0)
    x0, w0 = torch.rand(5, 3, dtype=torch.float64) * 3, torch.rand(5, dtype=torch.float64) * 3
    res = []
    for qn in (TorchQNode(ops, 3), ref):
        x, w = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        out = torch.stack(qn(x, weights=w), -1)
        (out * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)).sum().backward()
        res.append((out.detach(), x.grad, w.grad))
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-10)


def test_effective_circuit_params_are_the_ones_outputs_depend_on():
    """A last-layer Z rotation commutes with the Z-type gates after it and with the <Z>
    readout, so no output depends on it; PennyLane's own gradients agree."""
    from circuits import param_counts
    qnode, shapes = get_circuit({"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 2,
                                 "device": "default.qubit"})
    torch.manual_seed(0)
    w = {k: (torch.rand(s, dtype=torch.float64) * 6).requires_grad_() for k, s in sorted(shapes.items())}
    x = (torch.rand(5, 4, dtype=torch.float64) * 2 - 1) * 3
    out = torch.stack(list(qnode(x, **w)), -1)
    g = torch.autograd.grad((out * torch.randn(5, 4, dtype=torch.float64)).sum(), list(w.values()))
    g = dict(zip(w, g))
    assert g["weights_u1"][-1, :, 1].abs().max() < 1e-12             # last RZ on the first half: dead
    assert (g["weights_u1"][:-1].abs() > 1e-6).all() and (g["weights_u2"].abs() > 1e-6).all()
    assert param_counts({"circuit": "qufex_circuit", "n_qubits": 4, "n_layers": 2}) == (16, 14)
    for c in ("qbnet_circuit", "strongly_entangling", "reupload_circuit"):  # one per qubit
        assert param_counts({"circuit": c, "n_qubits": 4, "n_layers": 2}) == (24, 20)
    head = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4, "n_layers": 2})
    lm = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "n_layers": 2,
                    "adapter_layers": 2})
    assert count_parameters(head)["quantum"] == 16 and count_parameters(head)["quantum_effective"] == 14
    assert count_parameters(lm)["quantum"] == 32 and count_parameters(lm)["quantum_effective"] == 28
    assert count_parameters(get_model({"model": "fourier_head", "random_backbone": ENC}))["quantum_effective"] == 0
    from circuits import _PARAM_COUNTS
    _PARAM_COUNTS.clear()
    with torch.no_grad():  # diagnose.py builds models under no_grad, before anything was counted
        assert get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4}).mixer.n_effective == 6


@pytest.mark.parametrize("cfg", [{"shots": 500}, {"diff_method": "parameter-shift"},
                                 {"device": "lightning.qubit"}], ids=["shots", "param-shift", "lightning"])
def test_non_backprop_paths_train_through_trainable_inputs(cfg):
    """In the model the angles come from the trainable compressor, so the broadcast
    inputs need gradients too (parameter-shift alone refuses broadcast tapes)."""
    import warnings
    if cfg.get("device") == "lightning.qubit":
        pytest.importorskip("pennylane_lightning")
    qnode, shapes = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1, **cfg})
    w = {k: torch.rand(s, requires_grad=True) for k, s in shapes.items()}
    x = torch.rand(4, 3, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = torch.stack(list(qnode(x, **w)), -1)
    assert out.shape == (4, 3)
    out.sum().backward()
    assert w["weights"].grad.abs().sum() > 0 and x.grad.abs().sum() > 0
    if "shots" not in cfg:  # exact methods agree with backprop
        ref_qnode, _ = get_circuit({"circuit": "qbnet_circuit", "n_qubits": 3, "n_layers": 1})
        x2, w2 = x.detach().clone().requires_grad_(), {k: v.detach().clone().requires_grad_() for k, v in w.items()}
        torch.stack(list(ref_qnode(x2, **w2)), -1).sum().backward()
        assert torch.allclose(x.grad, x2.grad, atol=1e-4) and torch.allclose(w["weights"].grad, w2["weights"].grad,
                                                                            atol=1e-4)


def test_quantum_head_trains_with_finite_shots():
    model = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 2, "n_layers": 1,
                       "circuit": "qbnet_circuit", "device": "default.qubit", "shots": 200, "angle_norm": "none"})
    feats = torch.randn(3, 32)
    loss = torch.nn.functional.cross_entropy(model.head(feats), torch.tensor([0, 1, 0]))
    loss.backward()
    assert model.compress.net[1].weight.grad.abs().sum() > 0 and model.mixer.weights["weights"].grad is not None
