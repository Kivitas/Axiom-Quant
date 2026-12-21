"""Deterministic, auditable decision policy: probabilities over states -> exposure, with EXECUTE / ABSTAIN / BLOCKED.

Design (reimplemented in the spirit of RHEN's ``DecisionPolicy``; no RHEN code is copied, RHEN is not imported here):

1. **Constraints** are checked first. An option (a target exposure ``w`` to the market, the rest in cash) is *admissible* iff
   ``w >= 0`` when shorting is disallowed and ``|w| <= max_leverage``. The evidence must also contain the required fields and
   be finite, otherwise the whole decision is **BLOCKED** (reason listed). No admissible option -> BLOCKED.
2. **Utility x probability ranking.** ``score(o) = sum_s P(s) U[o, s]`` where ``P`` is the engine's calibrated probability over
   the task's states ``s`` and ``U[o, s]`` is the payoff of option ``o`` if state ``s`` occurs. RHEN's ranking is
   ``P(option) * utility(option)`` (a diagonal ``U``); this is its generalisation to a payoff matrix. As in RHEN, payoffs must
   be non-negative (``ValueError`` otherwise): :func:`shift_nonnegative` subtracts the global minimum, which adds a constant to
   every score (``sum_s P(s) = 1``) and so never changes the ranking. Ties resolve to the lowest exposure (deterministic).
3. **Abstention.** If the upstream gate says "do not answer", or the engine's confidence ``max_s P(s)`` is below
   ``min_confidence``, the outcome is **ABSTAIN**: nothing is executed and the position falls back to a documented default
   (``fallback="hold"``: keep the previous position; or a fixed number, e.g. 0.5 = half in the market).
4. Otherwise **EXECUTE** with the top-scoring admissible option.

A **BLOCKED** decision also keeps the previous position (clipped into the constraints). The policy is a pure function of
``(probs, evidence, gate, previous position)``: it keeps no hidden state, so decisions at ``t`` cannot depend on data after ``t``
(tested by altering all later data). Limits: payoff matrices are estimated on the train split only and are in-sample for it;
exposures are a small discrete grid; there are no per-trade cost terms in the ranking (costs enter the backtest, not the policy).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

EXECUTE, ABSTAIN, BLOCKED = "EXECUTE", "ABSTAIN", "BLOCKED"
OUTCOMES = (EXECUTE, ABSTAIN, BLOCKED)


@dataclass(frozen=True)
class Constraints:
    max_leverage: float = 1.0  # cap on the exposure (1.0 = no leverage)
    allow_short: bool = False
    required_evidence: tuple[str, ...] = ("rv21", "rv21_z")


@dataclass
class Decision:
    outcome: str
    option: str | None  # name of the chosen option (None if ABSTAIN / BLOCKED)
    target: float  # target exposure to the market after this decision
    confidence: float  # max_s P(s) of the engine (NaN if unavailable)
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)  # option -> expected payoff (shifted, non-negative)

    def to_payload(self) -> dict:
        """Plain-JSON form (finite floats only) for the audit trail."""
        return {"outcome": self.outcome, "option": self.option, "target": float(self.target),
                "confidence": None if not math.isfinite(self.confidence) else float(self.confidence),
                "reasons": list(self.reasons), "scores": {k: float(v) for k, v in self.scores.items()}}


def shift_nonnegative(U: np.ndarray) -> np.ndarray:
    """Subtract the global minimum so that every payoff is >= 0 (ranking-invariant, see the module docstring)."""
    U = np.asarray(U, float)
    return U - U.min()


def mv_utility(excess: np.ndarray, w: float, risk_aversion: float = 4.0) -> float:
    """Realised mean-variance utility ``w mean(x) - (A/2) w^2 var(x)`` of a constant exposure ``w`` (daily units).

    ``excess`` are daily excess returns of the market; the cash leg earns the risk-free rate so only the excess matters."""
    x = np.asarray(excess, float)
    return float(w * x.mean() - 0.5 * risk_aversion * w * w * x.var(ddof=1))


class UtilityPolicy:
    """Policy over a discrete grid of exposures. ``options`` maps name -> exposure; ``payoff[o, s]`` is non-negative."""

    def __init__(self, options: Mapping[str, float], payoff: np.ndarray, constraints: Constraints | None = None,
                 min_confidence: float = 0.0, fallback: str | float = "hold", initial_position: float = 0.5):
        self.names = list(options)
        self.weights = np.array([float(options[n]) for n in self.names])
        self.payoff = np.asarray(payoff, float)
        if self.payoff.shape[0] != len(self.names) or self.payoff.ndim != 2:
            raise ValueError("payoff must have one row per option")
        if not np.isfinite(self.payoff).all() or (self.payoff < 0).any():
            raise ValueError("payoffs must be finite and non-negative (use shift_nonnegative)")
        self.constraints = constraints or Constraints()
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if not (fallback == "hold" or (isinstance(fallback, (int, float)) and not isinstance(fallback, bool) and math.isfinite(float(fallback)))):
            raise ValueError("fallback must be 'hold' or a finite number")
        self.min_confidence = float(min_confidence)
        self.fallback = fallback
        self.initial = float(initial_position)

    # ------------------------------------------------------------------
    def _clip(self, w: float) -> float:
        c = self.constraints
        lo = -c.max_leverage if c.allow_short else 0.0
        return float(min(max(w, lo), c.max_leverage))

    def admissible(self) -> np.ndarray:
        c = self.constraints
        ok = np.abs(self.weights) <= c.max_leverage + 1e-12
        if not c.allow_short:
            ok &= self.weights >= 0.0
        return ok

    def fallback_position(self, prev: float | None) -> float:
        base = self.initial if prev is None else prev
        return self._clip(base if self.fallback == "hold" else float(self.fallback))

    def decide(self, probs: Sequence[float], evidence: Mapping[str, float], prev: float | None, answer: bool = True,
               gate_reason: str = "") -> Decision:
        p = np.asarray(probs, float)
        held = self._clip(self.initial if prev is None else prev)
        blocked: list[str] = []
        for k in self.constraints.required_evidence:
            v = evidence.get(k, float("nan"))
            try:
                ok_v = v is not None and not isinstance(v, bool) and math.isfinite(float(v))
            except (TypeError, ValueError):
                ok_v = False
            if not ok_v:
                blocked.append(f"missing required evidence '{k}'")
        if p.shape != (self.payoff.shape[1],) or not np.isfinite(p).all() or abs(p.sum() - 1.0) > 1e-6:
            blocked.append("engine probabilities are not a finite distribution over the task's states")
        ok = self.admissible()
        if not ok.any():
            blocked.append("no admissible option under the constraints")
        if blocked:
            return Decision(BLOCKED, None, held, float("nan"), blocked)
        scores = self.payoff @ p
        conf = float(p.max())
        sc = {n: float(s) for n, s in zip(self.names, scores, strict=True)}
        cand = np.where(ok)[0]
        best = max(cand, key=lambda i: (round(float(scores[i]), 12), -self.weights[i]))  # tie -> lowest exposure
        if not answer:
            return Decision(ABSTAIN, None, self.fallback_position(prev), conf, [f"gate: {gate_reason or 'abstain'}"], sc)
        if conf < self.min_confidence:
            return Decision(ABSTAIN, None, self.fallback_position(prev), conf,
                            [f"confidence {conf:.3f} < min_confidence {self.min_confidence:.3f}"], sc)
        return Decision(EXECUTE, self.names[best], self._clip(self.weights[best]), conf,
                        [f"top expected payoff: {self.names[best]}"], sc)


def combine(decisions: Sequence[Decision], prev: float | None, initial: float = 0.5) -> Decision:
    """Combined rule over several sub-decisions: the exposure is the MINIMUM of the sub-targets (conservative).

    EXECUTE only if every sub-decision executes; any BLOCKED -> BLOCKED; otherwise ABSTAIN. A non-executing sub-decision
    already carries its own fallback position as its target, so the minimum is taken over those too."""
    if not decisions:
        raise ValueError("decisions must not be empty")
    tgt = min(d.target for d in decisions)
    if any(d.outcome == BLOCKED for d in decisions):
        out = BLOCKED
    elif any(d.outcome == ABSTAIN for d in decisions):
        out = ABSTAIN
    else:
        out = EXECUTE
    reasons = [f"[{i}] {d.outcome}: " + "; ".join(d.reasons) for i, d in enumerate(decisions)]
    conf = float(np.nanmin([d.confidence for d in decisions])) if any(math.isfinite(d.confidence) for d in decisions) \
        else float("nan")
    return Decision(out, "min_exposure" if out == EXECUTE else None, float(tgt), conf, reasons)
