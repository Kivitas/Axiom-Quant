"""Frozen backbones for the Arlo head: (B2) a tiny public Hugging Face BERT on a TEXT rendering of the evidence, and (B3)
a small numeric-native encoder over per-feature tokens, pretrained self-supervised (masked-value prediction) on the TRAIN
split states only. Both are frozen (requires_grad False, eval mode, ``torch.no_grad``) and run ONCE per decision set; the
hidden states are cached as ``arlo_head.Feats``.

Text renderings of a state (B2): ``raw`` (the dataset's own rounded numbers), ``digits2`` (2 significant digits),
``bucket`` (within-train quintile words: very low ... very high), ``rank`` (within-train percentile 0-99 as an integer).
Missing/NaN values are rendered ``missing`` (never filled). Which rendering helps a text encoder is a HYPOTHESIS tested in
the benchmark, not an assumption.

B3: token_j = feature_embedding_j + piecewise-linear numeric embedding of x_j (per-feature quantile bins fitted on train)
or a learned mask embedding for a missing/masked value; a learned CLS token; a small pre-norm transformer. Pretraining:
mask 25% of the observed feature values, predict their probit-transformed train-rank. Limits: tiny model, a few thousand
training states, no claim that it learns more than the marginal/correlation structure of the 15 evidence numbers.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import ndtri

from .arlo_head import Feats
from .evidence import FEATURE_NAMES, evidence_vector
from .tasks import OUT_DIR, TASKS, read_jsonl

HF_MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
HF_REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"  # revision of the model repo that was downloaded and used
CACHE_DIR = Path(os.environ.get("AXIOM_MODEL_CACHE", Path.home() / ".cache" / "axiom_models"))
RENDER_MODES = ("raw", "digits2", "bucket", "rank")
BUCKET_WORDS = ("very low", "low", "mid", "high", "very high")


# ------------------------------------------------------------------------------------------------ data
def load_examples(task: str, split: str, root: Path = OUT_DIR) -> dict:
    """Examples of a split: evidence dicts + matrix X (NaN = missing), canonical labels y, per-example option class ids."""
    spec = TASKS[task]
    lines = read_jsonl(root / task / f"{split}.jsonl")
    q0 = lines[0]["questions"][0] if lines else {"question": spec.question}
    states = [ln["state"] for ln in lines]
    X = np.array([evidence_vector(s) for s in states]) if lines else np.empty((0, len(FEATURE_NAMES)))
    if spec.primitive == "choice":
        opt_ids = np.array([[spec.options.index(o) for o in ln["questions"][0]["options"]] for ln in lines], int)
        y = np.array([spec.options.index(ln["questions"][0]["options"][ln["questions"][0]["label"]]) for ln in lines], int)
    else:
        opt_ids = None
        y = np.array([int(bool(ln["questions"][0]["label"])) for ln in lines], int)
    return {"states": states, "X": X, "y": y, "opt_ids": opt_ids, "dates": [ln.get("date") for ln in lines],
            "question": q0["question"]}


# ------------------------------------------------------------------------------------------------ text rendering
class Renderer:
    """Turns an evidence dict into text; quantile edges / rank tables are fitted on TRAIN states only."""

    def __init__(self, mode: str, X_train: np.ndarray, question: str):
        if mode not in RENDER_MODES:
            raise ValueError(f"unknown rendering {mode!r}")
        self.mode, self.question = mode, question
        self.sorted = [np.sort(X_train[:, j][np.isfinite(X_train[:, j])]) for j in range(X_train.shape[1])]

    def _fmt(self, j: int, v: float) -> str:
        if not math.isfinite(v):
            return "missing"
        if self.mode == "raw":
            return f"{v:g}"
        if self.mode == "digits2":
            return f"{float(f'{v:.2g}'):g}"
        s = self.sorted[j]
        if len(s) == 0:
            return "missing"
        u = float(np.searchsorted(s, v, side="right")) / len(s)
        if self.mode == "rank":
            return str(min(99, int(u * 100)))
        return BUCKET_WORDS[min(4, int(u * 5))]

    def render(self, x: np.ndarray) -> str:
        return self.question + " " + " ; ".join(f"{n} {self._fmt(j, float(x[j]))}" for j, n in enumerate(FEATURE_NAMES))


# ------------------------------------------------------------------------------------------------ B2: Hugging Face
class HFEncoder:
    """Frozen tiny BERT. ``encode_texts`` -> (query = [CLS] state, states, mask); options encoded by the same model."""

    def __init__(self, model_id: str = HF_MODEL_ID, revision: str = HF_REVISION, cache_dir: Path = CACHE_DIR):
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        path = snapshot_download(model_id, revision=revision, cache_dir=str(cache_dir),
                                 allow_patterns=["config.json", "vocab.txt", "model.safetensors"])
        self.model_id, self.revision = model_id, revision
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))

    @torch.no_grad()
    def _forward(self, texts: list[str], max_len: int, batch: int, pad_to: int | None = None):
        enc = self.tok(texts, padding="longest", truncation=True, max_length=max_len, return_tensors="pt")
        ids, att = enc["input_ids"], enc["attention_mask"]
        outs = [self.model(input_ids=ids[i : i + batch], attention_mask=att[i : i + batch]).last_hidden_state
                for i in range(0, len(texts), batch)]
        return torch.cat(outs), att.bool(), ids

    def encode_texts(self, texts: list[str], max_len: int = 256, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        h, att, _ = self._forward(texts, max_len, batch)
        return h, att

    def encode_options(self, names: list[str]) -> torch.Tensor:
        """Masked mean over each option's own word-piece states (special tokens excluded) -> [N, d]."""
        from .arlo_head import masked_mean_pool

        h, att, ids = self._forward(list(names), 64, 64)
        special = torch.zeros_like(att)
        for sid in self.tok.all_special_ids:
            special |= ids == sid
        return masked_mean_pool(h, att & ~special)

    def features(self, texts: list[str], opt_ids: np.ndarray | None) -> Feats:
        h, att = self.encode_texts(texts)
        return Feats(h[:, 0].clone(), h, att, None if opt_ids is None else torch.as_tensor(opt_ids, dtype=torch.long))


# ------------------------------------------------------------------------------------------------ B3: numeric tokens
class NumericTokenEncoder(nn.Module):
    """Per-feature tokens (feature embedding + piecewise-linear numeric embedding) -> pre-norm transformer with a CLS token."""

    def __init__(self, n_features: int = len(FEATURE_NAMES), d: int = 64, layers: int = 2, heads: int = 4, n_bins: int = 16):
        super().__init__()
        self.F, self.d, self.n_bins = n_features, d, n_bins
        self.feat_emb = nn.Parameter(torch.randn(n_features, d) * 0.1)
        self.ple_w = nn.Parameter(torch.randn(n_features, n_bins, d) * (n_bins**-0.5))
        self.mask_emb = nn.Parameter(torch.randn(n_features, d) * 0.1)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        block = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.recon = nn.Linear(d, 1)  # pretraining head only (not used downstream)
        self.register_buffer("edges", torch.zeros(n_features, n_bins + 1))
        self.register_buffer("cdf_x", torch.zeros(n_features, 1))
        self.fitted = False
        self._sorted: list[np.ndarray] = []

    def fit_stats(self, X_train: np.ndarray) -> None:
        """Quantile bin edges and rank tables from TRAIN states only."""
        E = np.zeros((self.F, self.n_bins + 1))
        self._sorted = []
        for j in range(self.F):
            col = X_train[:, j][np.isfinite(X_train[:, j])]
            self._sorted.append(np.sort(col))
            e = np.quantile(col, np.linspace(0, 1, self.n_bins + 1)) if len(col) else np.linspace(0, 1, self.n_bins + 1)
            e = e + np.arange(self.n_bins + 1) * 1e-9 * (1 + np.abs(e).max())  # strictly increasing
            E[j] = e
        self.edges.copy_(torch.as_tensor(E, dtype=torch.float32))
        self.fitted = True

    def probit_rank(self, X: np.ndarray) -> np.ndarray:
        """Train-rank of each value mapped through the normal quantile function (target of pretraining); NaN stays NaN."""
        Z = np.full(X.shape, np.nan)
        for j in range(self.F):
            s = self._sorted[j]
            ok = np.isfinite(X[:, j])
            if len(s) and ok.any():
                u = (np.searchsorted(s, X[ok, j], side="left") + np.searchsorted(s, X[ok, j], side="right")) / (2.0 * len(s))
                Z[ok, j] = ndtri(np.clip(u, 0.5 / len(s), 1 - 0.5 / len(s)))
        return Z

    def _ple(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, F] -> piecewise-linear encoding [B, F, n_bins] (fraction of each quantile bin that x has filled)."""
        lo, hi = self.edges[:, :-1], self.edges[:, 1:]
        return ((x.unsqueeze(-1) - lo) / (hi - lo)).clamp(0.0, 1.0)

    def tokens(self, x: torch.Tensor, hide: torch.Tensor | None = None) -> torch.Tensor:
        """x [B, F] (NaN = missing); ``hide`` [B, F] bool masks extra values (pretraining)."""
        miss = ~torch.isfinite(x)
        if hide is not None:
            miss = miss | hide
        num = torch.einsum("bfk,fkd->bfd", self._ple(torch.nan_to_num(x)), self.ple_w)
        tok = self.feat_emb + torch.where(miss.unsqueeze(-1), self.mask_emb.expand_as(num), num)
        return tok

    def forward(self, x: torch.Tensor, hide: torch.Tensor | None = None) -> torch.Tensor:
        tok = self.tokens(x, hide)
        h = self.tf(torch.cat([self.cls.expand(len(x), -1, -1), tok], 1))
        return self.norm(h)  # [B, 1 + F, d]; position 0 is CLS

    def pretrain(self, X_train: np.ndarray, steps: int = 1200, batch: int = 128, lr: float = 2e-3, rate: float = 0.25,
                 seed: int = 0) -> dict:
        """Masked-value prediction on TRAIN states only (MSE on probit-ranks of the hidden values); returns the loss curve."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.fit_stats(X_train)
        Z = torch.as_tensor(self.probit_rank(X_train), dtype=torch.float32)
        Xt = torch.as_tensor(X_train, dtype=torch.float32)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-2)
        n, curve, t0 = len(Xt), [], time.perf_counter()
        self.train()
        for s in range(steps):
            idx = torch.as_tensor(rng.integers(0, n, batch))
            x, z = Xt[idx], Z[idx]
            obs = torch.isfinite(z)
            hide = (torch.as_tensor(rng.random(x.shape) < rate)) & obs
            hide[~hide.any(1), torch.as_tensor(rng.integers(0, self.F, int((~hide.any(1)).sum())))] = True
            hide &= obs
            if not hide.any():
                continue
            pred = self.recon(self(x, hide)[:, 1:]).squeeze(-1)
            loss = ((pred - torch.nan_to_num(z)) ** 2)[hide].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if s % 20 == 0:
                curve.append((s, float(loss.detach())))
        self.freeze()
        # held-in diagnostic: masked-value MSE of a fixed 25% mask against the variance (=1 for probit ranks) baseline
        g = torch.Generator().manual_seed(seed + 1)
        hide = (torch.rand(Xt.shape, generator=g) < rate) & torch.isfinite(Z)
        with torch.no_grad():
            pred = self.recon(self(Xt, hide)[:, 1:]).squeeze(-1)
            mse = float(((pred - torch.nan_to_num(Z)) ** 2)[hide].mean())
            var = float((torch.nan_to_num(Z)[hide] ** 2).mean())
        return {"curve": curve, "final_masked_mse": mse, "marginal_mse": var, "steps": steps,
                "seconds": time.perf_counter() - t0, "n_train_states": n}

    def freeze(self) -> NumericTokenEncoder:
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    @torch.no_grad()
    def features(self, X: np.ndarray, opt_ids: np.ndarray | None, batch: int = 1024) -> Feats:
        self.eval()
        x = torch.as_tensor(X, dtype=torch.float32)
        h = torch.cat([self(x[i : i + batch]) for i in range(0, len(x), batch)])
        return Feats(h[:, 0].clone(), h[:, 1:].clone(), torch.ones(h.shape[0], h.shape[1] - 1, dtype=torch.bool),
                     None if opt_ids is None else torch.as_tensor(opt_ids, dtype=torch.long))
