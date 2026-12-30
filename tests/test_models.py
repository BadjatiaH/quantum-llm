"""Models: every registered head and adapter, the mixers (Fourier surrogates span the
circuit), penalties, initialisation, checkpoints and the registry's guards."""
import pytest
import torch

from circuits import CIRCUIT_REGISTRY, get_circuit
from models import CLASSIFIER_REGISTRY, LM_REGISTRY, count_parameters, get_model
from helpers import DEC, ENC, LLAMA, circuit_outputs


@pytest.mark.parametrize("name", list(CLASSIFIER_REGISTRY))
def test_classifier_forward_backward(name):
    model = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
    ids = torch.randint(0, 50, (3, 8))
    logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (3, 2)
    logits.sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())  # backbone frozen
    if name == "quantum_head":
        assert count_parameters(model)["quantum"] > 0
        assert all(p.grad is not None for p in model.mixer.weights.values())


@pytest.mark.parametrize("name", list(LM_REGISTRY))
def test_adapter_lm(name):
    torch.manual_seed(0)
    model = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "adapter_layers": 2,
                       "gate_init": 0.1})
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, labels=ids)
    out.loss.backward()
    assert all(a.gate.grad is not None for a in model.adapters)
    # min_new_tokens: DEC's eos is token 0, which a random model emits now and then (~0.3% of
    # draws end both rows early), so without it the length check was flaky
    out = model.generate(ids[:, :3], max_new_tokens=3, min_new_tokens=3, do_sample=False, pad_token_id=0)
    assert out.shape == (2, 6)


@pytest.mark.parametrize("name", list(LM_REGISTRY))
def test_adapter_lm_llama_architecture(name):
    """SmolLM is a Llama-architecture model; every adapter must hook into it and start as identity."""
    model = get_model({"model": name, "random_backbone": LLAMA, "n_qubits": 4, "n_layers": 2,
                       "device": "torch"}).eval()
    ids = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        with_adapter = model(ids).logits
        model.remove_hooks()
        without = model(ids).logits
    assert torch.equal(with_adapter, without)


def test_zero_gate_is_identity():
    model = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4}).eval()
    ids = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        with_adapter = model(ids).logits
        model.remove_hooks()
        without = model(ids).logits
    assert torch.equal(with_adapter, without)


@pytest.mark.parametrize("name", list(CIRCUIT_REGISTRY))
def test_tensor_fourier_spans_circuit(name):
    """The fourier_head basis contains every function the circuit can output."""
    from models.mixers import FourierMixer
    cfg = {"circuit": name, "n_qubits": 4, "n_layers": 2}
    _, shapes = get_circuit(cfg)
    torch.manual_seed(0)
    w = {k: torch.rand(s) * 6.28 for k, s in shapes.items()}
    X = (torch.rand(1500, 4) * 2 - 1) * torch.pi
    Y = circuit_outputs(cfg, X, w)
    m = FourierMixer({**cfg, "fourier_mode": "tensor"})
    cos, sin = m._per_qubit(X)
    b = torch.cat([torch.ones_like(cos[..., :1]), cos, sin], -1)
    f = b[:, 0]
    for i in range(1, 4):
        f = (f.unsqueeze(-1) * b[:, i].unsqueeze(1)).flatten(1)
    f = f.double()
    resid = f @ torch.linalg.lstsq(f, Y).solution - Y
    assert resid.abs().max() < 1e-6


@pytest.mark.parametrize("mode", ["tensor", "separable", "lowrank", "cp"])
def test_fourier_modes_forward(mode):
    import contextlib
    from models.mixers import FourierMixer
    # the CP model has no per-frequency coefficients to penalise, and says so
    with (pytest.warns(UserWarning, match="no effect with fourier_mode=cp") if mode == "cp"
          else contextlib.nullcontext()):
        m = FourierMixer({"circuit": "reupload_circuit", "n_qubits": 3, "n_layers": 2, "fourier_mode": mode,
                          "fourier_rank": 2, "fourier_spectral": 0.1})
    out = m((torch.rand(5, 3) * 2 - 1) * torch.pi)
    assert out.shape == (5, 3)
    loss = out.sum() + (m.penalty() if m.penalty() is not None else 0)
    loss.backward()


def test_spectral_degree_matches_features():
    """degree[f] must be the total frequency of tensor feature f (checked on single-angle probes)."""
    from models.mixers import FourierMixer
    m = FourierMixer({"circuit": "reupload_circuit", "n_qubits": 3, "n_layers": 2, "fourier_mode": "tensor"})
    assert m.degree.shape[0] == 5 ** 3 and m.degree[0] == 0 and m.degree.max() == 3 * 2
    # a feature's frequency in qubit q shows up when only angle q varies: compare to its degree
    t = torch.linspace(-torch.pi, torch.pi, 257)[:-1]
    total = torch.zeros(125)
    for q in range(3):
        a = torch.full((256, 3), 0.7)
        a[:, q] = t
        spec = torch.fft.rfft(m.tensor_features(a), dim=0).abs()
        total += (spec > 1e-6 * spec.max()).float().mul(torch.arange(spec.shape[0]).unsqueeze(1)).amax(0)
    assert torch.equal(total, m.degree)


def test_cp_match_has_circuit_param_count():
    from models.mixers import FourierMixer, circuit_param_count
    cfg = {"circuit": "qufex_circuit", "n_qubits": 8, "n_layers": 2, "fourier_mode": "cp", "fourier_rank": "match"}
    m = FourierMixer(cfg)
    assert circuit_param_count(cfg, effective=False) == 32 and circuit_param_count(cfg) == 28
    assert sum(p.numel() for p in m.parameters()) == 32   # rank 1: the CP size closest to 28


def test_penalties_reach_the_loss():
    model = get_model({"model": "fourier_l2_head", "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
    assert model.penalty() is not None and model.penalty() > 0
    assert get_model({"model": "fourier_head", "random_backbone": ENC, "n_qubits": 4}).penalty() is None
    assert get_model({"model": "linear_head", "random_backbone": ENC}).penalty() is None


def test_mixer_lr_applies_to_every_mixer():
    from utils import param_groups
    for name in ("quantum_head", "mlp_head", "fourier_sep_head"):
        model = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4, "n_layers": 1})
        groups = param_groups(model, 1e-3, 1e-2)
        assert len(groups) == 2 and groups[1]["lr"] == 1e-2
        assert sum(p.numel() for p in groups[1]["params"]) == count_parameters(model)["mixer"] > 0


def test_models_compared_at_a_seed_differ_only_in_the_mixer_at_init():
    from utils import set_seed
    heads, adapters = {}, {}
    for name in ("quantum_head", "fourier_head", "mlp_head", "compress_only_head"):
        set_seed(0)
        heads[name] = get_model({"model": name, "random_backbone": ENC, "n_qubits": 4})
    for name in ("quantum_adapter_lm", "fourier_adapter_lm", "mlp_adapter_lm"):
        set_seed(0)
        adapters[name] = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "adapter_layers": 2})
    ref = heads.pop("quantum_head")
    for m in heads.values():
        assert all(torch.equal(a, b) for a, b in zip(m.compress.state_dict().values(), ref.compress.state_dict().values()))
        assert torch.equal(m.fc.weight, ref.fc.weight) and torch.equal(m.fc.bias, ref.fc.bias)
    ref = adapters.pop("quantum_adapter_lm")
    for m in adapters.values():
        for a, b in zip(m.adapters, ref.adapters):
            assert all(torch.equal(x, y) for x, y in zip(a.expand.state_dict().values(), b.expand.state_dict().values()))
            assert all(torch.equal(x, y) for x, y in zip(a.compress.state_dict().values(), b.compress.state_dict().values()))


def test_restart_reinitialises_only_the_trained_part():
    from utils import set_seed

    def build(name, backbone, **kw):
        set_seed(3)
        return get_model({"model": name, "random_backbone": backbone, "n_qubits": 4, "seed": 3, **kw})

    def same(a, b):
        return all(torch.equal(x, y) for x, y in zip(a.values(), b.values()))
    plain, r0, r1 = (build("mlp_matched_head", ENC, **kw) for kw in ({}, {"restart": 0}, {"restart": 1}))
    assert same(plain.trained_state(), r0.trained_state())          # restart 0 is the plain seed
    assert same(plain.backbone.state_dict(), r1.backbone.state_dict())  # the frozen (random) backbone stays
    assert not same(plain.trained_state(), r1.trained_state())      # the head starts elsewhere
    lm0, lm1 = (build("mlp_adapter_lm", DEC, adapter_layers=1, **kw) for kw in ({}, {"restart": 1}))
    assert same(lm0.lm.state_dict(), lm1.lm.state_dict())
    assert not same(lm0.adapters.state_dict(), lm1.adapters.state_dict())
    # a restart's stream is none of the default streams of other seeds (a pretrained backbone
    # draws no random numbers, so the head of seed s starts from torch.manual_seed(s)'s stream)
    from models.backbone import seed_trained_part
    draws = {}
    for seed in range(20):
        torch.manual_seed(seed)
        draws[("default", seed)] = tuple(torch.rand(4).tolist())
        for restart in (1, 2, 3):
            seed_trained_part({"seed": seed, "restart": restart})
            draws[(restart, seed)] = tuple(torch.rand(4).tolist())
    assert len(set(draws.values())) == len(draws)


def test_frozen_backbones_stay_in_eval_mode():
    clf = get_model({"model": "quantum_head", "random_backbone": ENC, "n_qubits": 4, "device": "torch"}).train()
    assert not clf.backbone.training and clf.compress.training
    lm = get_model({"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "device": "torch"}).train()
    assert not lm.lm.training and lm.adapters.training


@pytest.mark.parametrize("name", ["quantum_adapter_lm", "bottleneck_adapter_lm"])
def test_adapters_under_half_precision_backbone(name):
    model = get_model({"model": name, "random_backbone": DEC, "n_qubits": 4, "device": "torch", "gate_init": 0.1})
    model.lm.to(torch.bfloat16)
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, labels=ids)
    out.loss.backward()
    assert all(p.dtype == torch.float32 for p in model.adapters.parameters())
    assert model.adapters[0].gate.grad is not None


def test_angle_norm_none_keeps_every_angle_informative():
    """A LayerNorm over the n pre-angles fixes their mean and variance: at 1 qubit the angle is
    constant, at 2 only signs are left. angle_norm=none passes them on unconstrained."""
    import warnings
    from models.mixers import Compressor
    torch.manual_seed(0)
    x = torch.randn(64, 32)
    with pytest.warns(UserWarning, match="angle_norm=layer with n_qubits=1"):
        assert Compressor(32, 1)(x).abs().max() == 0                          # no input information
    with pytest.warns(UserWarning, match="only the sign"):
        two = Compressor(32, 2)(x)                  # +-tanh(1)*pi, softened only where the two are close
        assert torch.allclose(two[:, 0], -two[:, 1]) and (two.abs() > 2.3).float().mean() > 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = Compressor(32, 2, "none")(x)
        assert torch.unique(a.round(decimals=3)).numel() > 100
        layer8 = Compressor(32, 8)(x)                                         # mean 0, variance 1 before tanh
        assert torch.allclose(torch.atanh(layer8 / torch.pi).mean(-1), torch.zeros(64), atol=1e-4)
    for name in ("quantum_head", "fourier_head"):
        m = get_model({"model": name, "random_backbone": ENC, "n_qubits": 2, "angle_norm": "none"})
        m.head(torch.randn(3, 32)).sum().backward()


@pytest.mark.parametrize("cfg", [
    {"model": "quantum_head", "random_backbone": ENC},
    {"model": "quantum_adapter_lm", "random_backbone": DEC}], ids=["classifier", "lm"])
def test_trained_state_includes_unfrozen_blocks(cfg):
    cfg = {**cfg, "n_qubits": 4, "device": "torch", "unfreeze_last_n": 1, "gate_init": 0.1}
    torch.manual_seed(0)
    a = get_model(cfg)
    with torch.no_grad():  # move every trained weight away from its initial value
        for p in a.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    state = a.trained_state()
    prefix = "backbone." if "head" in cfg["model"] else "lm."
    assert any(k.startswith(prefix) for k in state)                    # the unfrozen block is saved...
    assert len(state) < len(a.state_dict())                              # ...the frozen rest is not
    torch.manual_seed(0)
    b = get_model(cfg)
    b.load_trained_state(state)
    a.eval(), b.eval()
    ids = torch.randint(0, 50, (2, 6))
    out = (lambda m: m(ids, torch.ones_like(ids))) if "head" in cfg["model"] else (lambda m: m(ids).logits)
    assert torch.allclose(out(a), out(b), atol=1e-6)
    with pytest.raises(RuntimeError):                                    # a trained weight missing -> refuse
        b.load_trained_state({k: v for k, v in state.items() if not k.startswith(prefix)})


def test_adapter_only_checkpoints_still_load():
    cfg = {"model": "quantum_adapter_lm", "random_backbone": DEC, "n_qubits": 4, "device": "torch"}
    a, b = get_model(cfg), get_model(cfg)
    b.load_trained_state({k: v for k, v in a.adapters.state_dict().items()})  # earlier format: adapters only
    assert all(torch.equal(x, y) for x, y in zip(a.adapters.parameters(), b.adapters.parameters()))


def test_config_overriding_what_defines_a_model_is_warned_about():
    import warnings
    base = {"random_backbone": ENC, "n_qubits": 4, "n_layers": 1}
    with pytest.warns(UserWarning, match="entangle=True"):
        get_model({**base, "model": "quantum_noent_head", "entangle": True})
    with pytest.warns(UserWarning, match="mixer='quantum'"):
        get_model({**base, "model": "fourier_head", "mixer": "quantum"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_model({**base, "model": "quantum_head", "entangle": False})  # a variant, not an override
        get_model({**base, "model": "quantum_noent_head", "entangle": False})


def test_missing_model_fails_before_loading_anything():
    from train_classifier import run as run_cls
    from train_lm import run as run_lm
    for run in (run_cls, run_lm):
        with pytest.raises(ValueError, match="no model given"):
            run({"backbone": "/nonexistent", "dataset": {"name": "/nonexistent"}})
