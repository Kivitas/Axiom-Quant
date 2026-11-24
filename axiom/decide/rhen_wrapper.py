"""Small typed wrapper around RHEN (pinned submodule) for training and inference on AXIOM decision tasks.

RHEN is a non-autoregressive decision engine: ONE forward pass over a packed (JSON-serialised) state plus typed questions
returns, per question, option probabilities, a Helmholtz free energy ``E = -tau * logsumexp(scores / tau)`` and (through the
returned option / query latents) enough information for its geometric abstention gate. This module only

* exposes a small, frozen config (:class:`RhenRunConfig`) over RHEN's 128-parameter ``EOSConfig`` (CPU ``tiny`` preset with
  optional overrides) and RHEN's own ``rhen.research.train.Trainer`` (loss, optimiser, schedule, MoE balancing are RHEN's);
* renders the numeric ``state`` in several ways (:class:`StateRenderer`: raw / 2 significant digits / bucket words /
  within-train quantile ranks) because the state is structured numbers that the model reads as TEXT;
* turns RHEN outputs into probabilities over the CANONICAL class order of each task (``axiom.decide.tasks.class_index``):
  choice options are shuffled per example (mapped back by name); RHEN's noul order is (yes, no) and ours is (no, yes);
* trains with validation-based model selection (RHEN's ``Trainer.train_step`` in a loop; the best validation-log-loss
  state dict is restored) and records the learning curve.

RHEN is imported ONLY through :mod:`axiom.decide.rhen_import`; its generic top-level shim modules (``config``, ``model``,
``tokenizer`` ...) are put on ``sys.path`` only inside :func:`rhen_session` and purged from ``sys.modules`` afterwards.

Limits: tiny models (millions of parameters, mostly the token embedding), trained for tens to hundreds of optimiser steps
from scratch; B = 1 forward passes (RHEN's packer has no cross-example batching); no claim about the full 246M config.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import metrics as M
from .rhen_import import RHEN_ROOT, load_rhen, rhen_path
from .tasks import TASKS, class_index

RENDERINGS = ("raw", "sig2", "bins", "qrank")
BIN_WORDS = ("very low", "low", "mid", "high", "very high")
_SHIM_STEMS = {p.stem for p in RHEN_ROOT.glob("*.py")} | {"cli", "optim"}


# ------------------------------------------------------------------------------------------------ config
@dataclass(frozen=True)
class RhenRunConfig:
    """Training / evaluation recipe for one RHEN run (everything that is not data)."""

    preset: str = "tiny"
    model_overrides: tuple = ()  # ((key, value), ...) applied on top of the preset (hashable, JSON-friendly)
    seed: int = 0
    max_steps: int = 60
    batch_size: int = 4  # decision examples per optimiser step
    lr: float = 1e-3
    warmup_steps: int = 5
    eval_every: int = 20  # validation log-loss (selection subset) every N steps
    val_select_n: int = 60
    rendering: str = "raw"
    num_loops: int | None = None  # RHEN recurrent loops at inference/training (None = model default)
    threads: int = 2
    order_consistency_coef: float = 0.0

    def validate(self) -> None:
        if self.rendering not in RENDERINGS:
            raise ValueError(f"rendering must be one of {RENDERINGS}")
        if self.max_steps < 1 or self.batch_size < 1 or self.eval_every < 1:
            raise ValueError("max_steps, batch_size, eval_every must be >= 1")
        if self.lr <= 0:
            raise ValueError("lr must be positive")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model_overrides"] = [list(kv) for kv in self.model_overrides]
        return d


# ------------------------------------------------------------------------------------------------ import hygiene
def _purge_shims() -> None:
    for key in list(sys.modules):
        if "." in key or key == "rhen":
            continue
        mod = sys.modules[key]
        f = getattr(mod, "__file__", None) or ""
        nm = getattr(mod, "__name__", "")
        if (key in _SHIM_STEMS and str(RHEN_ROOT) in f) or (nm.startswith("rhen.") and nm != key):
            del sys.modules[key]


_DEPTH = [0]


@contextlib.contextmanager
def rhen_session(threads: int = 2):
    """Temporarily expose RHEN's shim modules (needed by its Trainer / packer / loss imports); purge them afterwards.
    Re-entrant: only the outermost session removes the path and purges the shims."""
    import torch

    torch.set_num_threads(threads)
    load_rhen()
    _DEPTH[0] += 1
    try:
        if _DEPTH[0] == 1:
            with rhen_path():
                yield
        else:
            yield
    finally:
        _DEPTH[0] -= 1
        if _DEPTH[0] == 0:
            _purge_shims()


# ------------------------------------------------------------------------------------------------ rendering
class StateRenderer:
    """Re-presents the numeric state dict. ``raw``: unchanged (the 2-3 decimal values as written); ``sig2``: two significant
    digits; ``bins``: one of five quantile-bucket words per feature (train quintiles); ``qrank``: integer 0..99 within-train
    percentile rank. Edges / ranks are fitted on TRAIN states only. Missing values (None) stay None."""

    def __init__(self, mode: str, sorted_train: dict[str, np.ndarray] | None = None):
        if mode not in RENDERINGS:
            raise ValueError(f"unknown rendering {mode!r}")
        self.mode = mode
        self.sorted_train = sorted_train or {}

    @classmethod
    def fit(cls, mode: str, states: list[dict]) -> StateRenderer:
        keys = sorted({k for s in states for k in s})
        st = {}
        for k in keys:
            v = np.array([s[k] for s in states if s.get(k) is not None], float)
            st[k] = np.sort(v[np.isfinite(v)])
        return cls(mode, st)

    def _frac(self, k: str, v: float) -> float:
        a = self.sorted_train.get(k)
        if a is None or len(a) == 0:
            return 0.5
        return float(np.searchsorted(a, v, side="right")) / len(a)

    def __call__(self, state: dict) -> dict:
        if self.mode == "raw":
            return dict(state)
        out = {}
        for k, v in state.items():
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                out[k] = v
            elif self.mode == "sig2":
                out[k] = float(f"{v:.2g}")
            elif self.mode == "bins":
                out[k] = BIN_WORDS[min(4, int(self._frac(k, v) * 5))]
            else:  # qrank
                out[k] = int(min(99, math.floor(self._frac(k, v) * 100)))
        return out


# ------------------------------------------------------------------------------------------------ data helpers
def tag_questions(line: dict) -> dict:
    """Return a copy of a task JSONL line whose questions carry their ``task`` name (needed for canonical mapping)."""
    ln = dict(line)
    ln["questions"] = [dict(q, task=q.get("task", line["task"])) for q in line["questions"]]
    return ln


def render_lines(lines: list[dict], renderer: StateRenderer) -> list[dict]:
    return [dict(ln, state=renderer(ln["state"])) for ln in lines]


def to_canonical(probs, q: dict, task: str) -> np.ndarray:
    """RHEN option probabilities -> probabilities over the task's canonical class order."""
    spec = TASKS[task]
    p = np.asarray(probs, float)
    if spec.primitive == "noul":  # RHEN order is (yes, no); canonical is (no, yes)
        return np.array([p[1], p[0]])
    if spec.primitive == "choice":
        out = np.zeros(len(spec.options))
        for i, name in enumerate(q["options"]):
            out[spec.options.index(name)] = p[i]
        return out
    return p


def canonical_label(q: dict, task: str) -> int:
    return class_index(TASKS[task], q)


def _write_jsonl(lines: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln, sort_keys=True) + "\n")


def _examples(lines: list[dict]):
    from rhen.research.data import DecisionExample

    return [DecisionExample.from_dict(ln) for ln in lines]


# ------------------------------------------------------------------------------------------------ trained model
@dataclass
class TrainedRhen:
    cfg: RhenRunConfig
    model: object
    tokenizer: object
    renderer: StateRenderer
    n_params: int
    train_seconds: float
    best_step: int
    curve: list[dict] = field(default_factory=list)  # {"step", "train_loss", "val_ll"}


@dataclass
class QuestionPreds:
    P: np.ndarray  # (n, K) canonical probabilities
    y: np.ndarray  # (n,) canonical labels
    free_energy: np.ndarray
    hull: np.ndarray  # distance of the query latent to the option-latent convex hull (NaN if not requested)
    perm_tv: np.ndarray  # total-variation between the original and an option-permuted evaluation (NaN if not requested)
    perm_flip: np.ndarray
    rows: np.ndarray  # row index of the example in the input list


def predict(tr: TrainedRhen, lines: list[dict], hull: bool = False, order_check: bool = False, seed: int = 0,
            latencies: list | None = None) -> dict[str, QuestionPreds]:
    """One forward pass per example (all its questions jointly); returns canonical predictions per task name.

    ``lines`` are RAW task lines (states are rendered here with the fitted renderer; questions are tagged with their task).
    ``order_check`` re-evaluates choice questions with a random permutation of the options and reports TV / argmax flips."""
    import torch

    with rhen_session(tr.cfg.threads):
        from rhen.rhen import GeometricAbstentionGate
        from rhen_packer import get_rhen_packer

        packer = get_rhen_packer(tr.tokenizer)
        gate = GeometricAbstentionGate()
        rng = np.random.default_rng(seed)
        exs = _examples(render_lines([tag_questions(ln) for ln in lines], tr.renderer))
        tagged = [tag_questions(ln) for ln in lines]
        acc: dict[str, dict[str, list]] = {}
        tr.model.eval()
        with torch.no_grad():
            for r, (ex, raw) in enumerate(zip(exs, tagged, strict=True)):
                t0 = time.perf_counter()
                items = [q.packer_item() for q in ex.questions]
                res = tr.model.forward_rhen(packer.pack(state=ex.state, questions_and_options=items),
                                            num_loops=tr.cfg.num_loops)
                if latencies is not None:
                    latencies.append(time.perf_counter() - t0)
                perm_res = perms = None
                if order_check:
                    perms = [rng.permutation(len(q.options)) if q.primitive == "choice" else np.arange(len(q.options))
                             for q in ex.questions]
                    pit = [(it[0], [it[1][i] for i in p], it[2], it[3]) for it, p in zip(items, perms, strict=True)]
                    perm_res = tr.model.forward_rhen(packer.pack(state=ex.state, questions_and_options=pit),
                                                     num_loops=tr.cfg.num_loops)
                for i, q in enumerate(raw["questions"]):
                    task = q["task"]
                    d = acc.setdefault(task, {k: [] for k in ("P", "y", "fe", "hull", "tv", "flip", "row")})
                    probs = [float(x) for x in res[i]["probabilities"]]
                    Pc = to_canonical(probs, q, task)
                    d["P"].append(Pc)
                    d["y"].append(canonical_label(q, task))
                    fe = res[i].get("free_energy")
                    d["fe"].append(float("nan") if fe is None else float(fe))
                    d["row"].append(r)
                    h = float("nan")
                    if hull:
                        try:
                            h = gate.convex_hull_distance(res[i]["opt_layers"][-1][0].double().tolist(),
                                                          res[i]["q_layers"][-1][0, 0].double().tolist())
                        except (RuntimeError, ValueError, IndexError, KeyError):
                            h = float("nan")
                    d["hull"].append(h)
                    tv = flip = float("nan")
                    if perm_res is not None and q.get("primitive") == "choice":
                        pp = np.asarray(perm_res[i]["probabilities"], float)
                        back = np.zeros(len(pp))
                        back[perms[i]] = pp  # permuted slot j shows original option perms[i][j]
                        o = np.asarray(probs)
                        tv, flip = 0.5 * float(np.abs(o - back).sum()), float(o.argmax() != back.argmax())
                    d["tv"].append(tv)
                    d["flip"].append(flip)
    return {t: QuestionPreds(np.array(d["P"]), np.array(d["y"], int), np.array(d["fe"]), np.array(d["hull"]),
                             np.array(d["tv"]), np.array(d["flip"]), np.array(d["row"], int)) for t, d in acc.items()}


def _val_ll(tr: TrainedRhen, val_lines: list[dict]) -> float:
    preds = predict(tr, val_lines)
    ll = [M.log_loss(p.P, p.y) * len(p.y) for p in preds.values()]
    n = sum(len(p.y) for p in preds.values())
    return float(sum(ll) / n)


def train(train_lines: list[dict], val_lines: list[dict], cfg: RhenRunConfig, workdir: str | Path | None = None,
          verbose: bool = False) -> TrainedRhen:
    """Train RHEN from scratch with its own ``Trainer`` on ``train_lines`` (raw task lines) and select by validation
    log-loss on at most ``cfg.val_select_n`` evenly spaced ``val_lines``. Returns the restored best model."""
    cfg.validate()
    tl = [tag_questions(ln) for ln in train_lines]
    renderer = StateRenderer.fit(cfg.rendering, [ln["state"] for ln in tl])
    sel_idx = np.unique(np.linspace(0, len(val_lines) - 1, min(cfg.val_select_n, len(val_lines))).astype(int))
    val_sel = [val_lines[i] for i in sel_idx]
    tmp = tempfile.TemporaryDirectory() if workdir is None else None
    wd = Path(workdir or tmp.name)
    wd.mkdir(parents=True, exist_ok=True)
    _write_jsonl(render_lines(tl, renderer), wd / "train.jsonl")
    with rhen_session(cfg.threads):
        from rhen.research.train import TrainConfig, Trainer

        tc = TrainConfig(run_dir=str(wd / "run"), seed=cfg.seed, device="cpu", precision="fp32", preset=cfg.preset,
                         model_overrides=dict(cfg.model_overrides), decision_train=str(wd / "train.jsonl"),
                         decision_batch_size=cfg.batch_size, lr=cfg.lr, warmup_steps=cfg.warmup_steps,
                         max_steps=cfg.max_steps, eval_every=0, save_every=0, log_every=10**9, resume="never",
                         order_consistency_coef=cfg.order_consistency_coef, decision_num_loops=cfg.num_loops)
        trainer = Trainer(tc)
        out = TrainedRhen(cfg, trainer.model, trainer.tokenizer, renderer,
                          int(trainer.model.count_parameters()["total_parameters"]), 0.0, 0)
        best, best_state, win, t_train = math.inf, None, [], 0.0
        while trainer.step < cfg.max_steps:
            t0 = time.perf_counter()
            stats = trainer.train_step()
            t_train += time.perf_counter() - t0
            win.append(stats["decision_loss"])
            if trainer.step % cfg.eval_every == 0 or trainer.step == cfg.max_steps:
                v = _val_ll(out, val_sel)  # re-enters the session (nested; purge happens at the outermost exit only)
                out.curve.append({"step": trainer.step, "train_loss": float(np.mean(win)), "val_ll": v})
                if verbose:
                    print(f"  step {trainer.step}: train {np.mean(win):.4f} val_ll {v:.4f}", flush=True)
                win = []
                if v < best:
                    best, out.best_step = v, trainer.step
                    best_state = copy.deepcopy(trainer.model.state_dict())
        if best_state is not None:
            trainer.model.load_state_dict(best_state)
        trainer.model.eval()
        out.train_seconds = t_train
    if tmp is not None:
        tmp.cleanup()
    return out


def latency_profile(tr: TrainedRhen, lines: list[dict], n_single: int = 60, n_batch: int = 40) -> dict:
    """Inference latency on this CPU: per-decision wall time at batch 1 (pack + forward, one example per call; list of
    seconds) and amortised per-decision time over a back-to-back run of ``n_batch`` examples ('batched': RHEN's packer has
    no cross-example batching, so this is sequential throughput, not a vectorised batch)."""
    lat: list[float] = []
    predict(tr, lines[:n_single], latencies=lat)
    t0 = time.perf_counter()
    predict(tr, lines[n_single : n_single + n_batch])
    amort = (time.perf_counter() - t0) / n_batch
    a = np.array(lat[5:])  # drop warm-up calls
    return {"batch1_seconds": a.tolist(), "batch1_median": float(np.median(a)), "batch1_p95": float(np.quantile(a, 0.95)),
            "amortised_per_decision": float(amort), "n_questions_per_call": len(lines[0]["questions"])}
