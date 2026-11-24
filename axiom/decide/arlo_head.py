# MIT License
#
# Copyright (c) 2026 Sirisha Rajana (copyright holder of Kivitas/inky); standalone port with modifications by AXIOM
# contributors.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
# PROVENANCE (also listed in NOTICE.md): derived from Kivitas/inky@8b43285a6b4409ed2360ddf49b7a1b5638ccd8f5
# inky/arlo.py, relicensed MIT by the copyright holder (stated by the repository owner in this session, UNVERIFIED by
# the assistant). The Inky LICENSE file itself is proprietary; no other Inky file was copied.
"""Arlo: a small decision head (Choice and Noul) on the hidden states of ANY frozen encoder.

Standalone port of Inky's ``inky/arlo.py`` (``Arlo``, ``MultiHeadPointer``, ``choice_loss``, ``binary_loss``, masked
mean-pooling of options, head-only training loop) without Inky's ``InkyConfig`` / ``RMSNorm`` / language model.

Architecture (per decision)
  1. ``states [S, d]`` (hidden states of a frozen encoder, optional padding mask) are read by K latent slots with
     cross-attention; the slots refine each other through ``refine_steps`` gated updates (h <- a h + (1 - a) z).
  2. The question vector ``query [d]`` is steered by a softmax-matched summary of the slots (the slot that fits the
     query dominates; K = 1 reduces to a plain projection).
  3. Choice: the steered query attends over the SET of option vectors and is moved by the attended summary, then a
     multi-head bilinear pointer (low-rank, RMS-normalised) scores each option, so the score of an option depends on the
     others (``option_attention=False`` is the independent-scoring ablation). Noul: a linear read-out of the steered
     query gives one logit.
  4. Options are masked mean-pooled over their OWN tokens (``masked_mean_pool``); empty options are rejected.

Fixes relative to the critique of the original (docs/critique/arlo_metrics.md in Kivitas/inky)
  * ARLO-02 (prefix recomputed per option): the backbone is run ONCE per decision under ``torch.no_grad`` and its
    hidden states are CACHED; all options are scored in one batch against the cached states (see ``encoders`` for the
    measured saving).
  * ARLO-03: empty options raise ``ValueError``; options are pooled over their own tokens; the option set interacts.
  * ARLO-01 (trained flag lost on reload): the hybrid (``axiom.decide.hybrid``) saves a ``validated`` status WITH the
    checkpoint and restores it on load.
Not ported: Score / MultiChoice / Range / Extract / Cascade, Hopfield memory, KV modulation (as in Inky).

Pre-registered hypotheses (written BEFORE any benchmark run; ``benchmarks/phase5_arlo_head.py`` evaluates them with
exactly these criteria and reports HOLD or FAIL; 3 seeds, "SE" = standard error of the mean of the paired per-seed
differences, test split, so the evidence is weak by construction)
  H6  On r1_vol_high_next_20d (test), a frozen-encoder head reaches the quality of the classical baselines at a very
      small measured CPU cost: HOLDS if mean test AUROC >= AUROC(logreg) - 0.03 AND mean test log-loss <=
      log-loss(logreg) + 0.05 AND cached CPU latency of one decision (batch of 1, 2 threads) <= 5 ms. Parameters,
      training time and latency are reported either way. (Expected: probably FAILS on quality vs logreg.)
  H7  Option-set attention beats independent option scoring: HOLDS on a task if the mean test log-loss difference
      (independent minus attention) is > 0 and >= 2 SE; claimed overall only if it holds on BOTH s1_regime and r4_stance.
  H8  K = 8 slots beat K = 1: HOLDS on a task if mean test log-loss(K=1) - log-loss(K=8) > 0 and >= 2 SE; claimed
      overall only if it holds on a majority of {s1_regime, r1, r4_stance}.
  H2a Free-energy (logsumexp of logits) detects the S1 shift (test_ood vs test) better than max-softmax: HOLDS if the
      free-energy AUROC exceeds the max-softmax AUROC and the 95% block-bootstrap CI of the difference excludes 0.
  H2b Split conformal (alpha = 0.1) reaches coverage >= 1 - alpha - 2 SE_binomial on S1 test and loses coverage on
      test_ood (coverage < 1 - alpha - 2 SE); adaptive conformal is closer to 1 - alpha than split on test_ood.
  H3  The hybrid's abstention (answer-set of its verdict) has lower selective error than the best volatility-based gate
      (abs_rvz / low_vol / garch_agree, baselines.py) at the same coverage on r1 test: HOLDS if its risk is lower than
      the best of those gates' risk at that coverage.
  A head on a frozen encoder is NOT expected to beat logistic regression on the numeric features; if it does not, that
  is reported as such.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------ building blocks
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (learned gain, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


@dataclass
class ArloConfig:
    """Standalone configuration (replaces Inky's InkyConfig). ``hidden_size`` is the encoder's width."""

    hidden_size: int = 128
    dim: int = 64  # slot width r
    slots: int = 8  # K
    refine_steps: int = 2
    heads: int = 4  # pointer heads
    pointer_rank: int = 32
    eps: float = 1e-6
    option_attention: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def masked_mean_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of each option's OWN token states. ``tokens [N, L, d]``, ``mask [N, L]`` (True = real token) -> ``[N, d]``.

    An option without any real token has nothing to pool and is rejected (ValueError)."""
    if tokens.shape[0] == 0:
        raise ValueError("at least one option is required")
    m = mask.to(torch.bool)
    if (m.sum(1) == 0).any():
        raise ValueError("an option is empty; every option needs at least one token")
    w = m.unsqueeze(-1).to(tokens.dtype)
    return (tokens * w).sum(1) / w.sum(1)


class MultiHeadPointer(nn.Module):
    """Scores a query against options with several low-rank bilinear heads mixed by softmax-normalised weights."""

    def __init__(self, hidden_size: int, num_heads: int, rank: int, eps: float):
        super().__init__()
        self.rank = rank
        self.q_projs = nn.ModuleList(nn.Linear(hidden_size, rank, bias=False) for _ in range(num_heads))
        self.o_projs = nn.ModuleList(nn.Linear(hidden_size, rank, bias=False) for _ in range(num_heads))
        self.norm_q = nn.ModuleList(RMSNorm(rank, eps) for _ in range(num_heads))
        self.norm_o = nn.ModuleList(RMSNorm(rank, eps) for _ in range(num_heads))
        self.head_logits = nn.Parameter(torch.zeros(num_heads))

    def forward(self, query: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        """query [B, d], options [B, N, d] -> scores [B, N]."""
        w = torch.softmax(self.head_logits, 0)
        scores = query.new_zeros(options.shape[:2])
        for h in range(len(self.q_projs)):
            q = self.norm_q[h](self.q_projs[h](query))
            o = self.norm_o[h](self.o_projs[h](options))
            scores = scores + w[h] * torch.einsum("br,bnr->bn", q, o) / math.sqrt(self.rank)
        return scores


def choice_loss(scores: torch.Tensor, gold: torch.Tensor, option_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy over option scores [B, N] with gold option positions [B]."""
    if option_mask is not None:
        scores = scores.masked_fill(~option_mask, float("-inf"))
    return F.cross_entropy(scores, gold.long())


def binary_loss(logit: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with logits: logit [B], gold [B] in {0, 1}."""
    return F.binary_cross_entropy_with_logits(logit, gold.to(logit.dtype))


class Arlo(nn.Module):
    """K latent decision slots reading frozen-encoder states and feeding a Choice or Noul answer."""

    def __init__(self, cfg: ArloConfig):
        super().__init__()
        if cfg.slots < 1 or cfg.refine_steps < 0:
            raise ValueError("slots must be >= 1 and refine_steps >= 0")
        self.cfg = cfg
        d, r = cfg.hidden_size, cfg.dim
        self.refine_steps = cfg.refine_steps
        self.scale = r**-0.5
        self.slot_base = nn.Parameter(torch.randn(cfg.slots, r) * 0.02)
        self.q_proj = nn.Linear(r, r, bias=False)
        self.k_proj = nn.Linear(d, r, bias=False)
        self.v_proj = nn.Linear(d, r, bias=False)
        self.slot_gate = nn.Linear(2 * r, r)
        self.out_proj = nn.Linear(r, d, bias=False)
        self.out_norm = RMSNorm(d, cfg.eps)
        self.pointer = MultiHeadPointer(d, cfg.heads, cfg.pointer_rank, cfg.eps)
        self.binary_head = nn.Linear(d, 1)

    def read(self, states: torch.Tensor, state_mask: torch.Tensor | None = None) -> torch.Tensor:
        """states [B, S, d] (+ mask [B, S] True = real) -> slots [B, K, r] after the gated refinement."""
        B = states.shape[0]
        slots = self.slot_base.unsqueeze(0).expand(B, -1, -1)
        k, v = self.k_proj(states), self.v_proj(states)
        for _ in range(self.refine_steps):
            a = torch.matmul(self.q_proj(slots), k.transpose(-1, -2)) * self.scale
            if state_mask is not None:
                a = a.masked_fill(~state_mask.to(torch.bool).unsqueeze(1), float("-inf"))
            z = torch.matmul(torch.softmax(a, -1), v)
            alpha = torch.sigmoid(self.slot_gate(torch.cat([slots, z], -1)))
            slots = alpha * slots + (1.0 - alpha) * z
        return slots

    def summarise(self, query: torch.Tensor, states: torch.Tensor, state_mask: torch.Tensor | None = None) -> torch.Tensor:
        slots = self.out_proj(self.read(states, state_mask))  # [B, K, d]
        match = torch.einsum("bd,bkd->bk", query, slots) / math.sqrt(query.shape[-1])
        steer = self.out_norm(torch.einsum("bk,bkd->bd", torch.softmax(match, -1), slots))
        return query + steer

    def choice_scores(self, query: torch.Tensor, options: torch.Tensor, states: torch.Tensor,
                      state_mask: torch.Tensor | None = None, option_mask: torch.Tensor | None = None) -> torch.Tensor:
        """query [B, d], options [B, N, d], states [B, S, d] -> pre-softmax option scores [B, N].

        Permutation-equivariant in the options. With ``option_attention`` the steered query attends over the option set,
        so a score depends on the other options; without it each option is scored independently of the others."""
        if options.shape[1] == 0:
            raise ValueError("a choice needs at least one option")
        shifted = self.summarise(query, states, state_mask)
        if self.cfg.option_attention:
            match = torch.einsum("bd,bnd->bn", shifted, options) / math.sqrt(shifted.shape[-1])
            if option_mask is not None:
                match = match.masked_fill(~option_mask, float("-inf"))
            shifted = shifted + torch.einsum("bn,bnd->bd", torch.softmax(match, -1), options)
        scores = self.pointer(shifted, options)
        return scores if option_mask is None else scores.masked_fill(~option_mask, float("-inf"))

    def binary_logit(self, query: torch.Tensor, states: torch.Tensor, state_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.binary_head(self.summarise(query, states, state_mask)).squeeze(-1)


# ------------------------------------------------------------------------------------------------ cached features
@dataclass
class Feats:
    """Cached frozen-encoder outputs for a set of decisions (computed once, under no_grad).

    ``query [B, d]`` question vector, ``states [B, S, d]`` + ``mask [B, S]``; choice tasks also ``opt_ids [B, N]``:
    for each example the canonical class index of each (shuffled) option position."""

    query: torch.Tensor
    states: torch.Tensor
    mask: torch.Tensor
    opt_ids: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.query.shape[0]

    def take(self, idx) -> Feats:
        idx = torch.as_tensor(idx, dtype=torch.long)
        return Feats(self.query[idx], self.states[idx], self.mask[idx], None if self.opt_ids is None else self.opt_ids[idx])


class ArloDecider(nn.Module):
    """Arlo head + option bank + canonical-class output. Every parameter here is a HEAD parameter.

    ``task`` is ``"choice"`` (K classes; ``bank [K, d]`` holds the option vectors: a frozen encoder embedding passed as
    a tensor with ``train_bank=False``, or a trainable table with ``train_bank=True``) or ``"binary"`` (Noul)."""

    def __init__(self, cfg: ArloConfig, task: str, n_classes: int, bank: torch.Tensor | None = None, train_bank: bool = False):
        super().__init__()
        if task not in ("choice", "binary"):
            raise ValueError("task must be 'choice' or 'binary'")
        self.task, self.n_classes = task, n_classes
        self.arlo = Arlo(cfg)
        if task == "choice":
            if bank is None:
                bank = torch.randn(n_classes, cfg.hidden_size) * cfg.hidden_size**-0.5
            if train_bank:
                self.bank = nn.Parameter(bank.clone().float())
            else:
                self.register_buffer("bank", bank.clone().float())

    def option_scores(self, f: Feats) -> torch.Tensor:
        return self.arlo.choice_scores(f.query, self.bank[f.opt_ids], f.states, f.mask)

    def logits(self, f: Feats) -> torch.Tensor:
        """Canonical-class logits [B, K]: choice scores scattered back to class order; binary [0, z]."""
        if self.task == "binary":
            z = self.arlo.binary_logit(f.query, f.states, f.mask)
            return torch.stack([torch.zeros_like(z), z], -1)
        s = self.option_scores(f)
        out = s.new_zeros(s.shape[0], self.n_classes)
        return out.scatter(1, f.opt_ids, s)

    def loss(self, f: Feats, y: torch.Tensor) -> torch.Tensor:
        """``y`` canonical class index [B] (binary: 0/1)."""
        if self.task == "binary":
            return binary_loss(self.arlo.binary_logit(f.query, f.states, f.mask), y)
        gold = (f.opt_ids == y.unsqueeze(1)).long().argmax(1)  # position of the true class among the shuffled options
        return choice_loss(self.option_scores(f), gold)

    @torch.no_grad()
    def predict_logits(self, f: Feats, batch: int = 1024) -> np.ndarray:
        self.eval()
        return torch.cat([self.logits(f.take(range(i, min(i + batch, len(f))))) for i in range(0, len(f), batch)]).numpy()


def count_params(m: nn.Module, trainable_only: bool = True) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only))


def softmax_np(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _nll(logits: np.ndarray, y: np.ndarray) -> float:
    P = softmax_np(logits)
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))))


def fit_head(dec: ArloDecider, tr: Feats, y_tr: np.ndarray, va: Feats | None = None, y_va: np.ndarray | None = None, *,
             epochs: int = 30, lr: float = 2e-3, weight_decay: float = 1e-2, batch: int = 128, patience: int = 8,
             seed: int = 0) -> dict:
    """Head-only training loop (like ``train_arlo``): the backbone is not here at all (its states are cached tensors).

    AdamW on ``dec.parameters()`` only; early stopping on validation log-loss of the canonical probabilities (best
    weights restored). Returns the learning curves and timing. Deterministic given ``seed``."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in dec.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    y_t = torch.as_tensor(y_tr, dtype=torch.long if dec.task == "choice" else torch.float32)
    hist = {"train_loss": [], "val_loss": [], "best_epoch": 0}
    best, best_state, bad = math.inf, None, 0
    t0 = time.perf_counter()
    n = len(tr)
    for ep in range(epochs):
        dec.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            loss = dec.loss(tr.take(idx), y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        hist["train_loss"].append(tot / n)
        if va is not None:
            v = _nll(dec.predict_logits(va), y_va)
            hist["val_loss"].append(v)
            if v < best - 1e-5:
                best, bad, hist["best_epoch"] = v, 0, ep
                best_state = {k: t.detach().clone() for k, t in dec.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        dec.load_state_dict(best_state)
    hist["epochs_run"] = len(hist["train_loss"])
    hist["train_seconds"] = time.perf_counter() - t0
    return hist
