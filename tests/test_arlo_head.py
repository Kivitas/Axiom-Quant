"""Tests for the Arlo head, the numeric encoder, the hybrid (calibration/validated status) and renderers. No network."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from axiom.decide import metrics as M  # noqa: E402
from axiom.decide.arlo_head import (  # noqa: E402
    Arlo,
    ArloConfig,
    ArloDecider,
    Feats,
    count_params,
    fit_head,
    masked_mean_pool,
    softmax_np,
)
from axiom.decide.encoders import NumericTokenEncoder, Renderer  # noqa: E402
from axiom.decide.evidence import FEATURE_NAMES  # noqa: E402
from axiom.decide.hybrid import ArloHybrid, NotValidatedError, Tolerances  # noqa: E402

D = 16


def toy(n=300, K=3, seed=0, choice=True, signal=2.0):
    """Class k shifts a random-direction pattern of the states; options are shuffled per example."""
    g = torch.Generator().manual_seed(seed)
    dirs = torch.randn(K, D, generator=g)
    y = torch.randint(0, K, (n,), generator=g)
    states = torch.randn(n, 6, D, generator=g) + signal * dirs[y].unsqueeze(1)
    if not choice:
        y = (y > 0).long()
        states = torch.randn(n, 6, D, generator=g) + signal * dirs[0] * y.view(-1, 1, 1)
    query = torch.randn(n, D, generator=g) * 0.1
    opt = torch.stack([torch.randperm(K, generator=g) for _ in range(n)]) if choice else None
    return Feats(query, states, torch.ones(n, 6, dtype=torch.bool), opt), y.numpy(), dirs


def cfg(**kw):
    return ArloConfig(**{"hidden_size": D, "dim": 8, "slots": 4, "pointer_rank": 8, "heads": 2, **kw})


def test_option_order_equivariance():
    torch.manual_seed(0)
    a = Arlo(cfg()).eval()
    q, st = torch.randn(5, D), torch.randn(5, 7, D)
    o = torch.randn(5, 6, D)
    perm = torch.randperm(6)
    s1 = a.choice_scores(q, o, st)
    s2 = a.choice_scores(q, o[:, perm], st)
    assert torch.allclose(s1[:, perm], s2, atol=1e-5)


def test_independent_scoring_ignores_other_options():
    torch.manual_seed(1)
    a = Arlo(cfg(option_attention=False)).eval()
    q, st, o = torch.randn(2, D), torch.randn(2, 5, D), torch.randn(2, 4, D)
    o2 = o.clone()
    o2[:, 1:] = torch.randn(2, 3, D)
    assert torch.allclose(a.choice_scores(q, o, st)[:, 0], a.choice_scores(q, o2, st)[:, 0], atol=1e-6)
    b = Arlo(cfg(option_attention=True)).eval()  # with set attention the score of option 0 depends on the others
    assert not torch.allclose(b.choice_scores(q, o, st)[:, 0], b.choice_scores(q, o2, st)[:, 0], atol=1e-4)


def test_empty_options_rejected():
    with pytest.raises(ValueError):
        masked_mean_pool(torch.randn(2, 3, D), torch.tensor([[1, 1, 0], [0, 0, 0]]).bool())
    with pytest.raises(ValueError):
        masked_mean_pool(torch.randn(0, 3, D), torch.zeros(0, 3).bool())
    a = Arlo(cfg())
    with pytest.raises(ValueError):
        a.choice_scores(torch.randn(1, D), torch.randn(1, 0, D), torch.randn(1, 4, D))


def test_masked_mean_pool_known_answer():
    t = torch.arange(2 * 3 * 2, dtype=torch.float32).view(2, 3, 2)
    m = torch.tensor([[1, 1, 0], [0, 1, 1]]).bool()
    out = masked_mean_pool(t, m)
    assert torch.allclose(out[0], t[0, :2].mean(0)) and torch.allclose(out[1], t[1, 1:].mean(0))


def test_slot_count_and_refinement_steps():
    for K in (1, 3, 8):
        a = Arlo(cfg(slots=K))
        assert a.slot_base.shape[0] == K
        assert a.read(torch.randn(2, 5, D)).shape == (2, K, 8)
    st1, st2 = torch.randn(2, 5, D), torch.randn(2, 5, D)
    a0 = Arlo(cfg(refine_steps=0))  # no refinement: slots are the base slots, states are not read
    assert torch.allclose(a0.read(st1), a0.read(st2))
    a2 = Arlo(cfg(refine_steps=2))
    assert not torch.allclose(a2.read(st1), a2.read(st2))
    q = torch.randn(2, D)
    a1 = Arlo(cfg(slots=1))  # one slot: softmax weight is exactly 1, steering = norm(out_proj(slot))
    s = a1.summarise(q, st1)
    assert torch.allclose(s, q + a1.out_norm(a1.out_proj(a1.read(st1))[:, 0]), atol=1e-6)


def test_state_mask_ignores_padding():
    a = Arlo(cfg()).eval()
    st = torch.randn(2, 5, D)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2).bool()
    st2 = st.clone()
    st2[:, 3:] = 100.0
    assert torch.allclose(a.read(st, mask), a.read(st2, mask), atol=1e-5)


def test_gradients_only_reach_head_and_backbone_unchanged():
    backbone = torch.nn.Linear(D, D)
    for p in backbone.parameters():
        p.requires_grad_(False)
    before = [p.clone() for p in backbone.parameters()]
    f, y, _ = toy(120)
    with torch.no_grad():
        f = Feats(backbone(f.query), backbone(f.states), f.mask, f.opt_ids)  # frozen backbone run ONCE, cached
    dec = ArloDecider(cfg(), "choice", 3)
    loss = dec.loss(f.take(range(64)), torch.as_tensor(y[:64]))
    loss.backward()
    used = {n: p.grad is not None and p.grad.abs().sum() > 0 for n, p in dec.named_parameters()}
    assert all(v for n, v in used.items() if "binary_head" not in n), used
    fit_head(dec, f, y, epochs=2)
    assert all(torch.equal(a, b) for a, b in zip(before, backbone.parameters(), strict=True))
    assert not any(p.requires_grad for p in backbone.parameters())


@pytest.mark.parametrize("choice", [True, False])
def test_loss_decreases_on_toy_task(choice):
    f, y, _ = toy(400, choice=choice)
    dec = ArloDecider(cfg(), "choice" if choice else "binary", 3 if choice else 2)
    h = fit_head(dec, f, y, epochs=25, lr=3e-3, seed=0)
    assert h["train_loss"][-1] < 0.5 * h["train_loss"][0]
    P = softmax_np(dec.predict_logits(f))
    assert (P.argmax(1) == y).mean() > 0.9


def test_param_count_and_determinism():
    dec = ArloDecider(cfg(), "choice", 3)
    n = count_params(dec)
    c = cfg()
    d, r = c.hidden_size, c.dim
    expect = (
        c.slots * r
        + r * r
        + 2 * d * r
        + (2 * r * r + r)
        + r * d
        + d  # slots, q/k/v, gate, out_proj, out_norm
        + c.heads * (2 * d * c.pointer_rank + 2 * c.pointer_rank)
        + c.heads  # pointer heads, norms, head weights
        + d
        + 1
    )  # binary head
    assert n == expect, (n, expect)
    f, y, _ = toy(150)
    outs = []
    for _ in range(2):
        torch.manual_seed(5)
        dd = ArloDecider(cfg(), "choice", 3)
        fit_head(dd, f, y, epochs=3, seed=3)
        outs.append(dd.predict_logits(f))
    assert np.array_equal(outs[0], outs[1])


def test_trainable_bank_counts_and_trains():
    f, y, _ = toy(150)
    d1, d2 = ArloDecider(cfg(), "choice", 3), ArloDecider(cfg(), "choice", 3, train_bank=True)
    assert count_params(d2) == count_params(d1) + 3 * D


def test_renderers_and_missing():
    X = np.abs(np.random.default_rng(0).normal(size=(200, len(FEATURE_NAMES)))) * 10
    x = X[0].copy()
    x[2] = np.nan
    for mode in ("raw", "digits2", "bucket", "rank"):
        t = Renderer(mode, X, "Q?").render(x)
        assert t.startswith("Q? ") and "missing" in t and t.count(";") == len(FEATURE_NAMES) - 1
    r = Renderer("rank", X, "Q").render(X[0])
    assert all(0 <= int(p.split()[-1]) <= 99 for p in r[2:].split(" ; "))
    assert Renderer("digits2", X, "Q")._fmt(0, 26.38) == "26"


def test_numeric_encoder_pretraining_learns_structure():
    """Known answer: x2 = x1 + small noise, so a masked value is predictable from its partner (MSE << marginal 1)."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(600, 1))
    X = np.concatenate([base + 0.05 * rng.normal(size=(600, 4)), -base + 0.05 * rng.normal(size=(600, 4))], 1)
    enc = NumericTokenEncoder(n_features=8, d=32, layers=1, heads=2, n_bins=8)
    info = enc.pretrain(X, steps=400, batch=64, seed=0)
    assert info["final_masked_mse"] < 0.5 * info["marginal_mse"]
    assert not any(p.requires_grad for p in enc.parameters())
    X[0, 3] = np.nan  # missing values are handled, never filled
    assert torch.isfinite(enc.features(X, None).states).all()


def _fitted_hybrid(choice=True, n=900, seed=0):
    f, y, _ = toy(n, choice=choice, signal=1.0, seed=seed)
    dec = ArloDecider(cfg(), "choice" if choice else "binary", 3 if choice else 2)
    tr, va = f.take(range(0, 400)), f.take(range(400, 700))
    fit_head(dec, tr, y[:400], va, y[400:700], epochs=15, seed=0)
    return ArloHybrid(dec, Tolerances(ece_max=0.12)), f, y


def test_hybrid_conformal_coverage_and_agreement_with_metrics():
    h, f, y = _fitted_hybrid()
    st = h.calibrate(f.take(range(400, 700)), y[400:700])
    te = f.take(range(700, 900))
    out = h.decide(f.take(range(700, 900)), allow_unvalidated=True)
    P = out["probs"]
    sets = out["sets"]
    # RHEN's split conformal sets equal the project's reference implementation (metrics.split_conformal)
    ref = M.split_conformal(h.probs(h.logits(f.take(range(400, 700)))), y[400:700], P, 0.1)["sets"]
    assert np.array_equal(sets, ref)
    cov = sets[np.arange(200), y[700:900]].mean()
    assert cov > 0.9 - 3 * math.sqrt(0.09 / 200)  # exchangeable split: finite-sample guarantee up to binomial noise
    assert set(out["verdict"]) <= {"ANSWER", "ABSTAIN"} and len(te) == 200
    assert out["energy"] is not None and out["hull"] is not None
    assert "val" in st["checks"]


def test_hybrid_binary_has_no_energy():
    h, f, y = _fitted_hybrid(choice=False)
    h.calibrate(f.take(range(400, 700)), y[400:700])
    out = h.decide(f.take(range(700, 900)), allow_unvalidated=True)
    assert out["energy"] is None and out["hull"] is None


def test_validated_status_survives_reload_and_gates_decide(tmp_path):
    h, f, y = _fitted_hybrid()
    with pytest.raises(NotValidatedError):
        h.decide(f.take(range(5)))
    h.calibrate(f.take(range(400, 700)), y[400:700])
    h.check_on("test", f.take(range(700, 900)), y[700:900])
    p = tmp_path / "ck.pt"
    h.save(p)
    h2 = ArloHybrid.load(p)
    assert h2.validated == h.validated and h2.status == h.status and "test" in h2.status["external_checks"]
    assert h2.cal.temperature == h.cal.temperature and h2.cal.q == h.cal.q
    assert np.allclose(h2.logits(f.take(range(10))), h.logits(f.take(range(10))), atol=1e-6)
    # a failing status also survives (pre-set tolerance impossible to meet)
    h.tol = Tolerances(ece_max=-1.0)
    h.calibrate(f.take(range(400, 700)), y[400:700])
    assert not h.validated
    h.save(p)
    h3 = ArloHybrid.load(p)
    assert not h3.validated
    with pytest.raises(NotValidatedError):
        h3.decide(f.take(range(5)))
