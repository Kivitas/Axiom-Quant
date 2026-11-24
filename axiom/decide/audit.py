"""Tamper-evident audit trail of decisions using RHEN's ActionCard / ActionStagingEngine / MerkleActionLedger.

RHEN is imported ONLY through ``axiom.decide.rhen_import.load_rhen``. Every decision becomes one ``ActionCard`` staged through
``ActionStagingEngine.stage_action`` (HMAC-SHA256 over id, tier, type, title, persona, permissions, canonical payload JSON,
confidence and timestamp) and thereby appended to the engine's ``MerkleActionLedger`` (stage event).

Signing key: the engine is built with ``ephemeral_key=True`` (a fresh ``os.urandom(32)`` per run inside RHEN). This module never
reads, stores, prints or returns the key (only that an ephemeral key was used is recorded). Consequences: cards can be verified
only by the live engine of the same run; a stored audit file cannot be re-verified later (a limit, not hidden).

What is and is not covered (read from ``agent_tools.py``, verified by the tamper tests in ``tests/test_decision_pipeline.py``):
the HMAC covers the payload but NOT ``metadata``; a ledger leaf covers (event, card id, tier, status, signature, timestamp) but
NOT the payload directly, only through the signature. Hence :func:`verify_trail` checks (i) each card's HMAC, (ii) each leaf
recomputed from its card, and (iii) the Merkle root against a root checkpoint held outside the ledger. Dropping or reordering
entries is detected only against such an earlier root; the ledger lives in this process and does not resist a compromised process.
Overhead numbers are measured here (``measure_overhead``); RHEN's own performance claims are not used.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np

from .rhen_import import load_rhen

_AT = None


def _agent_tools():
    global _AT
    if _AT is None:
        _AT = load_rhen("agent_tools")
    return _AT


def evidence_digest(evidence: dict) -> str:
    """SHA-256 of the canonical JSON of the evidence row used for a decision (so the card commits to its inputs)."""
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class DecisionAudit:
    """Stage every decision as a signed ActionCard and keep the Merkle ledger root checkpoints."""

    ACTION_TYPE = {"EXECUTE": "execute", "ABSTAIN": "escalate", "BLOCKED": "notify"}

    def __init__(self, persona: str = "axiom-decision-pipeline"):
        AT = _agent_tools()
        self.engine = AT.ActionStagingEngine(ephemeral_key=True)
        self.persona = persona
        self.key_note = "ephemeral per-run key (os.urandom(32) inside ActionStagingEngine); never read, stored or logged"
        self.timings_us: list[float] = []
        self.cards = []

    def log(self, decision_payload: dict, title: str, confidence: float, evidence: dict | None = None,
            metadata: dict | None = None):
        """Stage one decision. ``decision_payload`` must be plain JSON data (finite numbers)."""
        payload = dict(decision_payload)
        if evidence is not None:
            payload["evidence_sha256"] = evidence_digest(evidence)
        conf = 0.0 if confidence is None or not np.isfinite(confidence) else float(confidence)
        at = self.ACTION_TYPE[decision_payload["outcome"]]
        t0 = time.perf_counter()
        card = self.engine.stage_action({"confidence": conf}, action_type=at, payload=payload, title=title,
                                        persona=self.persona, risk_tier="low", metadata=metadata)
        self.timings_us.append((time.perf_counter() - t0) * 1e6)
        self.cards.append(card)
        return card

    @property
    def ledger(self):
        return self.engine.merkle_ledger

    def root(self) -> str:
        return self.ledger.get_merkle_root()


def leaf_hash_of(ledger, card, event: str) -> str:
    """Recompute a ledger leaf hash from a card and its event exactly as ``record_event`` does."""
    data = json.dumps([event, card.id, card.risk_tier, card.status, card.signature, repr(float(card.timestamp))],
                      separators=(",", ":")).encode("ascii")
    return ledger._leaf_hash(data)


def verify_trail(engine, ledger, trusted_root: str, trusted_count: int | None = None) -> dict:
    """Full verification. Returns per-check booleans and an overall ``ok``.

    * ``cards_hmac``: every card's HMAC verifies under the engine's key;
    * ``leaves``: every stored leaf equals the hash recomputed from its (event, card) pair;
    * ``root``: the root rebuilt from the leaves equals ``trusted_root`` (a checkpoint taken earlier, outside the ledger);
    * ``count``: the number of leaves equals ``trusted_count`` (if given).
    The card status at stage time is 'staged'; cards that were later approved/executed would change their own leaf, so this
    trail only stages (a paper-trading record, nothing is executed)."""
    n = len(ledger.leaves)
    consistent_len = len(ledger.cards) == n and len(ledger.events) == n
    hm = all(engine.verify_action_digest(c) for c in ledger.cards) if consistent_len else False
    leaves_ok = consistent_len and all(
        leaf_hash_of(ledger, c, e) == h for c, e, h in zip(ledger.cards, ledger.events, ledger.leaves, strict=True))
    probe = type(ledger)()
    probe.leaves = list(ledger.leaves)
    probe._rebuild_tree()
    root_ok = probe.get_merkle_root() == trusted_root
    count_ok = True if trusted_count is None else (n == trusted_count)
    return {"cards_hmac": bool(hm), "leaves": bool(leaves_ok), "root": bool(root_ok), "count": bool(count_ok),
            "ok": bool(hm and leaves_ok and root_ok and count_ok)}


def verify_inclusion_sample(audit: DecisionAudit, indices) -> dict:
    """Inclusion proofs for the given leaf indices, each verified against the current root with the card's recomputed leaf."""
    L = audit.ledger
    root = L.get_merkle_root()
    res = []
    for i in indices:
        pr = L.generate_inclusion_proof(int(i))
        leaf = leaf_hash_of(L, L.cards[int(i)], L.events[int(i)])
        res.append(bool(L.verify_inclusion_proof(leaf, pr, root)))
    return {"n": len(res), "all_verified": bool(all(res)), "indices": [int(i) for i in indices]}


def tamper_tests(audit: DecisionAudit, rng: np.random.Generator) -> dict:
    """Mutate COPIES of the trail in four ways; verification of the untouched trail must pass and each mutation must fail."""
    eng, L = audit.engine, audit.ledger
    root, n = L.get_merkle_root(), len(L.leaves)
    out = {"untouched_ok": verify_trail(eng, L, root, n)["ok"]}

    def fresh():
        return copy.deepcopy(L)

    i = int(rng.integers(0, n))
    # 1. modify a card payload (flip the recorded target exposure) -> HMAC must fail
    L1 = fresh()
    L1.cards[i].payload["target"] = float(L1.cards[i].payload.get("target", 0.0)) + 0.25
    r1 = verify_trail(eng, L1, root, n)
    out["modify_payload"] = {"index": i, "detected": not r1["ok"], "checks": r1}
    # 2. drop a ledger entry (leaf, card and event together, then rebuild)
    L2 = fresh()
    j = int(rng.integers(0, n - 1))
    for lst in (L2.leaves, L2.cards, L2.events):
        del lst[j]
    L2._rebuild_tree()
    r2 = verify_trail(eng, L2, root, n)
    out["drop_entry"] = {"index": j, "detected": not r2["ok"], "checks": r2}
    # 3. reorder two entries
    L3 = fresh()
    a, b = sorted(int(v) for v in rng.choice(n, 2, replace=False))
    for lst in (L3.leaves, L3.cards, L3.events):
        lst[a], lst[b] = lst[b], lst[a]
    L3._rebuild_tree()
    r3 = verify_trail(eng, L3, root, n)
    out["reorder"] = {"indices": [a, b], "detected": not r3["ok"], "checks": r3}
    # 4. rewrite an outcome status field on a card (leaf commits to status) with the ledger left as it was
    L4 = fresh()
    L4.cards[i].status = "executed"
    r4 = verify_trail(eng, L4, root, n)
    out["modify_status"] = {"index": i, "detected": not r4["ok"], "checks": r4}
    # 5. truncate the tail (drop the last entry)
    L5 = fresh()
    for lst in (L5.leaves, L5.cards, L5.events):
        lst.pop()
    L5._rebuild_tree()
    r5 = verify_trail(eng, L5, root, n)
    out["truncate"] = {"detected": not r5["ok"], "checks": r5}
    # 6. an inclusion proof of a genuine leaf must FAIL against a tampered (reordered) ledger's root
    probe = L3.generate_inclusion_proof(a)
    leaf = L.leaves[a]
    out["old_proof_vs_reordered_root"] = {"detected": not L3.verify_inclusion_proof(leaf, probe, L3.get_merkle_root())}
    out["all_detected"] = bool(out["untouched_ok"] and all(
        out[k]["detected"] for k in ("modify_payload", "drop_entry", "reorder", "modify_status", "truncate")))
    return out


def measure_overhead(payloads: list[dict], sizes=(100, 400, 1600), n_proof: int = 100, seed: int = 0) -> dict:
    """Microseconds per decision for staging (HMAC + Merkle append), HMAC verification, and inclusion proof generate/verify,
    at several ledger sizes (the RHEN ledger rebuilds its whole tree on every append, so staging grows with ledger size:
    measured, not assumed). Fresh engine per size. Wall clock on this machine, shared CPU."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        a = DecisionAudit()
        pl = [payloads[i % len(payloads)] for i in range(n)]
        for k, p in enumerate(pl):
            a.log(p, f"decision {k}", p.get("confidence") or 0.0)
        t = np.array(a.timings_us)
        t0 = time.perf_counter()
        okc = all(a.engine.verify_action_digest(c) for c in a.cards)
        ver = (time.perf_counter() - t0) / n * 1e6
        idx = rng.integers(0, n, n_proof)
        root = a.root()
        tg, tv = [], []
        for i in idx:
            s0 = time.perf_counter()
            pr = a.ledger.generate_inclusion_proof(int(i))
            s1 = time.perf_counter()
            okp = a.ledger.verify_inclusion_proof(a.ledger.leaves[int(i)], pr, root)
            s2 = time.perf_counter()
            tg.append((s1 - s0) * 1e6)
            tv.append((s2 - s1) * 1e6)
            okc = okc and okp
        out[str(n)] = {"stage_us_median": float(np.median(t)), "stage_us_mean": float(t.mean()),
                       "stage_us_p95": float(np.quantile(t, 0.95)), "stage_us_last_100_mean": float(t[-100:].mean()),
                       "stage_total_ms": float(t.sum() / 1e3), "verify_hmac_us": float(ver),
                       "proof_generate_us_median": float(np.median(tg)), "proof_verify_us_median": float(np.median(tv)),
                       "all_ok": bool(okc)}
    return out
