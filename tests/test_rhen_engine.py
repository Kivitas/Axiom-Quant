"""Tests for the RHEN wrapper (axiom.decide.rhen_wrapper): known-answer mappings, rendering, determinism, learning on a toy.

No network and no real data: toy tasks with a known answer are generated here. Training uses RHEN's own Trainer (tiny CPU).
"""

import sys

import numpy as np
import pytest

pytest.importorskip("torch")

from axiom.decide import metrics as M  # noqa: E402
from axiom.decide import rhen_wrapper as W  # noqa: E402
from axiom.decide.rhen_import import RHEN_ROOT, leaked_shims  # noqa: E402

TASK = "r1_vol_high_next_20d"


def _toy(n, seed):
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = round(float(r.choice([-1, 1]) * r.uniform(0.3, 1)), 1)
        out.append(
            {
                "state": {"x": x},
                "task": TASK,
                "split": "train",
                "id": f"t{i}",
                "date": f"2000-01-{i % 28 + 1:02d}",
                "questions": [
                    {"question": "Is x positive?", "options": ["Yes", "No"], "primitive": "noul", "label": bool(x > 0)}
                ],
            }
        )
    return out


def test_config_validation():
    with pytest.raises(ValueError):
        W.RhenRunConfig(rendering="words").validate()
    with pytest.raises(ValueError):
        W.RhenRunConfig(max_steps=0).validate()
    with pytest.raises(ValueError):
        W.RhenRunConfig(lr=-1.0).validate()
    d = W.RhenRunConfig(model_overrides=(("hidden_size", 64),)).to_dict()
    assert d["model_overrides"] == [["hidden_size", 64]]


def test_renderer_known_answers():
    states = [{"a": float(v), "b": float(v) * 10, "c": None} for v in range(100)]
    raw = W.StateRenderer.fit("raw", states)
    assert raw(states[3]) == states[3]
    sig = W.StateRenderer.fit("sig2", states)
    assert sig({"a": 123.456, "b": 0.012345})["a"] == 120.0 and sig({"a": 123.456, "b": 0.012345})["b"] == 0.012
    q = W.StateRenderer.fit("qrank", states)
    assert q({"a": -5.0})["a"] == 0 and q({"a": 1e9})["a"] == 99  # outside the train range clips to the ends
    assert [q({"a": float(v)})["a"] for v in (10, 50, 89)] == [
        11,
        51,
        90,
    ]  # 100 equally spaced train values: floor(100 * F)
    b = W.StateRenderer.fit("bins", states)
    words = [b({"a": float(v)})["a"] for v in (0, 25, 50, 75, 99)]
    assert words == list(W.BIN_WORDS)
    assert b({"c": None})["c"] is None  # missing stays missing
    assert q({"a": 5.0, "b": 5.0}) == q({"a": 5.0, "b": 5.0})


def test_canonical_mapping_known_answers():
    # noul: RHEN order (yes, no) -> canonical (no, yes)
    assert W.to_canonical([0.8, 0.2], {"options": ["Yes", "No"]}, TASK).tolist() == [0.2, 0.8]
    # choice: options shuffled per example are mapped back by NAME
    opts = ["crisis", "calm", "stressed", "transition"]
    out = W.to_canonical([0.1, 0.2, 0.3, 0.4], {"options": opts}, "s1_regime")
    assert out.tolist() == [0.2, 0.4, 0.3, 0.1]  # canonical order calm, transition, stressed, crisis
    # score: identity
    assert W.to_canonical([0.1, 0.2, 0.3, 0.2, 0.2], {"options": []}, "r3_tail_risk_level").tolist() == [
        0.1,
        0.2,
        0.3,
        0.2,
        0.2,
    ]
    q = {"options": opts, "label": 1, "primitive": "choice"}
    assert W.canonical_label(q, "s1_regime") == 0  # label index 1 is 'calm' = canonical class 0


def test_train_predict_determinism_and_hygiene():
    tr, va, te = _toy(40, 0), _toy(12, 1), _toy(8, 2)
    cfg = W.RhenRunConfig(seed=3, max_steps=3, eval_every=3, val_select_n=8, batch_size=2, warmup_steps=1)
    m1 = W.train(tr, va, cfg)
    p1 = W.predict(m1, te)[TASK]
    p1b = W.predict(m1, te, hull=True, order_check=True)[TASK]
    assert np.array_equal(p1.P, p1b.P)  # repeated inference identical
    m2 = W.train(tr, va, cfg)
    assert np.array_equal(p1.P, W.predict(m2, te)[TASK].P)  # same seed -> identical model
    other = W.train(
        tr, va, W.RhenRunConfig(seed=4, max_steps=3, eval_every=3, val_select_n=8, batch_size=2, warmup_steps=1)
    )
    assert not np.array_equal(p1.P, W.predict(other, te)[TASK].P)  # different seed -> different model
    assert p1.P.shape == (8, 2) and np.allclose(p1.P.sum(1), 1.0, atol=1e-5)
    assert np.all(np.isfinite(p1.free_energy)) and np.all(np.isfinite(p1b.hull))
    assert np.all(np.isnan(p1b.perm_tv))  # noul questions are not permuted
    assert m1.n_params > 1e6 and len(m1.curve) == 1
    # the generic shim modules and the path must not leak out of the session
    assert str(RHEN_ROOT) not in sys.path and leaked_shims() == []


def test_choice_permutation_check_runs():
    r = np.random.default_rng(0)
    opts = ["calm", "transition", "stressed", "crisis"]
    lines = []
    for i in range(10):
        o = list(r.permutation(opts))
        lines.append(
            {
                "state": {"v": round(float(r.normal()), 2)},
                "task": "s1_regime",
                "split": "train",
                "id": f"s{i}",
                "questions": [{"question": "regime?", "options": o, "primitive": "choice", "label": o.index("calm")}],
            }
        )
    cfg = W.RhenRunConfig(seed=0, max_steps=2, eval_every=2, val_select_n=4, batch_size=2, warmup_steps=1)
    m = W.train(lines[:6], lines[6:8], cfg)
    p = W.predict(m, lines[8:], order_check=True)["s1_regime"]
    assert p.P.shape == (2, 4) and np.all(np.isfinite(p.perm_tv)) and np.all(p.perm_tv >= 0) and np.all(p.perm_tv <= 1)
    assert set(np.unique(p.perm_flip)) <= {0.0, 1.0}


def test_two_sample_auroc_ci_known_answers():
    from benchmarks.phase5_rhen_engine import two_sample_auroc_ci

    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 300)
    sep = two_sample_auroc_ci(a, a + 10.0, None, block=5, B=50, seed=0)
    assert sep["value"] == 1.0 and sep["lo"] > 0.99
    same = two_sample_auroc_ci(a, rng.normal(0, 1, 300), None, block=5, B=100, seed=0)
    assert same["lo"] < 0.5 < same["hi"]  # indistinguishable samples: CI covers 0.5
    d = two_sample_auroc_ci(a, a + 10.0, (a, a + 10.0), block=5, B=50, seed=0)
    assert d["diff_vs_other"]["value"] == 0.0


def test_build_joint_joins_on_date():
    from benchmarks.phase5_rhen_engine import REAL, build_joint

    def ln(t, d, st):
        return {
            "state": st,
            "task": t,
            "date": d,
            "questions": [{"question": "q", "options": ["Yes", "No"], "primitive": "noul", "label": True}],
        }

    per = {t: [] for t in REAL}
    per[REAL[0]] = [ln(REAL[0], "2020-01-01", {"x": 1}), ln(REAL[0], "2020-01-04", {"x": 2})]
    per[REAL[1]] = [ln(REAL[1], "2020-01-01", {"x": 1})]
    per[REAL[3]] = [ln(REAL[3], "2020-01-04", {"x": 2})]
    lines, info = build_joint(per, "train")
    assert [x["date"] for x in lines] == ["2020-01-01", "2020-01-04"]
    assert [[q["task"] for q in x["questions"]] for x in lines] == [[REAL[0], REAL[1]], [REAL[0], REAL[3]]]
    assert info["state_mismatches"] == 0 and info["questions_per_line"] == 2.0


@pytest.mark.slow
def test_toy_learning_loss_goes_down():
    """x>0 is learnable: RHEN's own loss falls well below its initial value and test accuracy beats chance by a wide margin."""
    tr, va, te = _toy(400, 0), _toy(100, 1), _toy(150, 2)
    m = W.train(tr, va, W.RhenRunConfig(seed=0, max_steps=100, lr=2e-3, eval_every=20, val_select_n=60))
    first, last = m.curve[0]["train_loss"], m.curve[-1]["train_loss"]
    assert last < 0.6 * first
    p = W.predict(m, te)[TASK]
    acc = M.accuracy(p.y, p.P.argmax(1))
    assert acc > 0.9  # chance 0.5: se = 0.04 at n = 150, so > 10 se
