"""Hybrid decision engine (E3): Arlo head logits -> temperature scaling (fitted on val) -> RHEN split-conformal and
adaptive-conformal sets -> free-energy OOD score and RHEN's geometric abstention gate -> verdict ANSWER / ABSTAIN, with a
``validated`` status saved INSIDE the checkpoint (the original Arlo's trained flag was lost on reload: ARLO-01).

RHEN is imported only through ``axiom.decide.rhen_import.load_rhen``. Used classes: ``RhenCalibrator.fit_temperature``
(golden-section NLL temperature), ``ConformalPredictionEngine`` (split conformal, nonconformity 1 - p_y),
``AdaptiveConformalEngine`` (Robbins-Monro threshold update, run here with the label delay of the task),
``EnergyOODDetector`` (E = -T logsumexp(logits / T), higher = more off-distribution; defined for K >= 2 class scores, NOT
applied to the binary Noul head whose logits are [0, z]) and ``GeometricAbstentionGate`` (free energy, empty conformal set,
convex-hull distance of the steered query to the option vectors; hull only for choice tasks).

Validation (``validate``): the validation split is cut in time order into halves A and B; temperature and conformal
quantile are fitted on A and CHECKED on B against pre-set tolerances: ECE <= ``ece_max`` and split-conformal coverage >=
1 - alpha - ``cov_se_mult`` * sqrt(alpha (1 - alpha) / n_B) (binomial standard error; labels are autocorrelated so this
is optimistic). ``validated`` = both pass. The deployed calibration is then refitted on all of val. Further checks on
other splits (e.g. test) can be recorded with ``check_on`` and are saved too, but they never change the verdict logic.
Thresholds of the gate are quantiles of the validation distribution (not hand-set): the free-energy and hull thresholds
are the ``(1 - ood_fpr)`` quantile of the val values, i.e. about ``ood_fpr`` of in-distribution states are flagged.
Limits: calibration is only as good as the (small, autocorrelated, time-ordered) val split; no guarantee under shift.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import metrics as M
from .arlo_head import ArloConfig, ArloDecider, Feats, softmax_np
from .rhen_import import load_rhen

_MCM = None


def _rhen():
    """(RhenCalibrator, ConformalPredictionEngine, AdaptiveConformalEngine, EnergyOODDetector) and the rhen module."""
    global _MCM
    if _MCM is None:
        mcm = load_rhen("meta_cognitive_monitor")
        _MCM = (mcm.RhenCalibrator, mcm.ConformalPredictionEngine, mcm.AdaptiveConformalEngine, mcm.EnergyOODDetector,
                load_rhen("rhen"))
    return _MCM


class NotValidatedError(RuntimeError):
    pass


@dataclass
class Tolerances:
    ece_max: float = 0.10
    cov_se_mult: float = 2.0
    alpha: float = 0.1
    ood_fpr: float = 0.05
    min_margin: float = 0.0  # 0 disables the gate's NeedClarification path (margin < 0 never happens)


@dataclass
class Calibration:
    temperature: float = 1.0
    q: float = 1.0
    cal_scores: list = field(default_factory=list)
    energy_threshold: float | None = None
    hull_threshold: float | None = None
    n_val: int = 0


class ArloHybrid:
    def __init__(self, decider: ArloDecider, tol: Tolerances | None = None):
        self.dec = decider
        self.tol = tol or Tolerances()
        self.cal = Calibration()
        self.status: dict = {"validated": False, "reason": "never validated", "checks": {}, "external_checks": {}}

    # ------------------------------------------------------------------ pieces
    @property
    def validated(self) -> bool:
        return bool(self.status.get("validated", False))

    def logits(self, f: Feats) -> np.ndarray:
        return self.dec.predict_logits(f)

    def probs(self, logits: np.ndarray, T: float | None = None) -> np.ndarray:
        return softmax_np(logits, self.cal.temperature if T is None else T)

    def energy(self, logits: np.ndarray) -> np.ndarray | None:
        """Free energy of the raw (unscaled) class logits; None for the binary head (not defined there)."""
        if self.dec.task == "binary":
            return None
        det = _rhen()[3]()
        return np.array([det.compute_energy(row.tolist(), 1.0) for row in logits])

    def _fit(self, logits: np.ndarray, y: np.ndarray) -> tuple[float, float, list]:
        Cal, Conf, _, _, _ = _rhen()
        T = Cal.fit_temperature(logits.tolist(), [int(v) for v in y])
        P = softmax_np(logits, T)
        scores = M.nonconformity(P, y).tolist()
        eng = Conf(self.tol.alpha)
        q = eng.calibrate(scores)
        return float(T), float(q), scores

    def conformal_sets(self, P: np.ndarray, q: float | None = None) -> np.ndarray:
        """RHEN split-conformal sets as a boolean matrix [n, K]."""
        Conf = _rhen()[1]
        eng = Conf(self.tol.alpha)
        eng.calibration_scores = list(self.cal.cal_scores)
        eng.quantile_threshold = float(self.cal.q if q is None else q)
        eng.calibrated = True
        S = np.zeros(P.shape, bool)
        for i, row in enumerate(P):
            S[i, eng.predict_set(row.tolist())["prediction_set"]] = True
        return S

    def adaptive_sets(self, P: np.ndarray, y: np.ndarray, delay: int = 0, eta: float = 0.02) -> np.ndarray:
        """RHEN adaptive conformal run on an ordered stream; the label of step r is revealed at step r + delay + 1."""
        Ada = _rhen()[2]
        eng = Ada(self.tol.alpha, eta, initial_quantile=self.cal.q if math.isfinite(self.cal.q) else 1.0)
        S = np.zeros(P.shape, bool)
        for t, row in enumerate(P):
            r = t - delay - 1
            if r >= 0:
                eng.update(int(y[r]), np.flatnonzero(S[r]).tolist())
            S[t, eng.predict_set(row.tolist())["prediction_set"]] = True
        return S

    def hull_distances(self, f: Feats) -> np.ndarray | None:
        """Distance of the head-steered query to the convex hull of the option vectors (choice only)."""
        if self.dec.task != "choice":
            return None
        gate = _rhen()[4].GeometricAbstentionGate()
        with torch.no_grad():
            self.dec.eval()
            sh = self.dec.arlo.summarise(f.query, f.states, f.mask)
            opts = self.dec.bank[f.opt_ids]
        return np.array([gate.convex_hull_distance(opts[i].numpy(), sh[i].numpy()) for i in range(len(f))])

    # ------------------------------------------------------------------ calibration + validation
    def _checks(self, logits, y, T, q) -> dict:
        P = softmax_np(logits, T)
        conf, correct = M.multiclass_conf_correct(P, y)
        sets = M.conformal_sets(P, q)
        cov = float(sets[np.arange(len(y)), y].mean())
        a = self.tol.alpha
        cov_min = 1 - a - self.tol.cov_se_mult * math.sqrt(a * (1 - a) / len(y))
        ece = float(M.ece(conf, correct))
        return {"n": int(len(y)), "ece": ece, "ece_max": self.tol.ece_max, "coverage": cov, "coverage_min": cov_min,
                "temperature": float(T), "pass_ece": bool(ece <= self.tol.ece_max), "pass_coverage": bool(cov >= cov_min),
                "pass": bool(ece <= self.tol.ece_max and cov >= cov_min)}

    def calibrate(self, f_val: Feats, y_val: np.ndarray) -> dict:
        """Validate on time-ordered halves of val, then refit temperature / conformal quantile / thresholds on all of val."""
        y_val = np.asarray(y_val, int)
        L = self.logits(f_val)
        h = len(y_val) // 2
        T_a, q_a, _ = self._fit(L[:h], y_val[:h])
        chk = self._checks(L[h:], y_val[h:], T_a, q_a)
        chk["fit_on"], chk["checked_on"] = "val first half", "val second half"
        T, q, scores = self._fit(L, y_val)
        self.cal = Calibration(T, q, scores, None, None, int(len(y_val)))
        E = self.energy(L)
        if E is not None:
            self.cal.energy_threshold = float(np.quantile(E, 1 - self.tol.ood_fpr))
        H = self.hull_distances(f_val)
        if H is not None:
            self.cal.hull_threshold = float(np.quantile(H, 1 - self.tol.ood_fpr))
        self.status = {"validated": bool(chk["pass"]), "reason": "pass" if chk["pass"] else "failed: " + ", ".join(
            k for k in ("pass_ece", "pass_coverage") if not chk[k]), "checks": {"val": chk},
            "external_checks": {}, "tolerances": asdict(self.tol)}
        return self.status

    def check_on(self, name: str, f: Feats, y: np.ndarray) -> dict:
        """Record a check of the deployed calibration on another split (e.g. test); stored with the checkpoint."""
        c = self._checks(self.logits(f), np.asarray(y, int), self.cal.temperature, self.cal.q)
        self.status.setdefault("external_checks", {})[name] = c
        return c

    # ------------------------------------------------------------------ decisions
    def decide(self, f: Feats, allow_unvalidated: bool = False) -> dict:
        """Calibrated probabilities, conformal sets, free energy and the ANSWER/ABSTAIN verdict for each decision."""
        if not self.validated and not allow_unvalidated:
            raise NotValidatedError(f"hybrid is not validated ({self.status.get('reason')}); pass allow_unvalidated=True "
                                    "to use it anyway")
        L = self.logits(f)
        P = self.probs(L)
        S = self.conformal_sets(P)
        E = self.energy(L)
        H = self.hull_distances(f)
        gate = _rhen()[4].GeometricAbstentionGate(
            free_energy_threshold=self.cal.energy_threshold if self.cal.energy_threshold is not None else float("inf"),
            max_conformal_set_size=0,
            hull_distance_threshold=self.cal.hull_threshold if self.cal.hull_threshold is not None else float("inf"),
            min_margin=self.tol.min_margin)
        verdict, reasons = [], []
        for i in range(len(P)):
            cs = {"prediction_set": np.flatnonzero(S[i]).tolist(), "calibrated": True}
            v = gate.evaluate(P[i].tolist(), None if E is None else float(E[i]), cs)
            if H is not None and H[i] > gate.hull_distance_threshold:  # hull detector (distance precomputed above)
                v.reasons.append(f"query outside option convex hull (d={H[i]:.4f})")
                v.decision = "Abstain"
            verdict.append("ANSWER" if v.should_answer else "ABSTAIN")
            reasons.append(v.reasons)
        return {"probs": P, "sets": S, "energy": E, "hull": H, "verdict": np.array(verdict), "reasons": reasons}

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        d = self.dec
        torch.save({"state_dict": d.state_dict(), "cfg": d.arlo.cfg.to_dict(), "task": d.task, "n_classes": d.n_classes,
                    "train_bank": isinstance(getattr(d, "bank", None), torch.nn.Parameter),
                    "calibration": asdict(self.cal), "status": self.status, "tolerances": asdict(self.tol)}, path)

    @classmethod
    def load(cls, path: str | Path) -> ArloHybrid:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        dec = ArloDecider(ArloConfig(**ck["cfg"]), ck["task"], ck["n_classes"], None, ck["train_bank"])
        dec.load_state_dict(ck["state_dict"])
        h = cls(dec, Tolerances(**ck["tolerances"]))
        h.cal = Calibration(**ck["calibration"])
        h.status = ck["status"]  # the validated flag SURVIVES reloading
        return h
