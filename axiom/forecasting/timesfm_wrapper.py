"""TimesFM 3.0 (PyTorch) wrapper that emits the same :class:`QuantileForecast` as every baseline.

THE REAL API (found by inspecting the installed ``timesfm==3.0.2`` wheel, which ships a second top-level package
``timesfm3``; the documentation is inconsistent about names):

* ``import timesfm3`` exposes its public names LAZILY (PEP 562 ``__getattr__``), so ``dir(timesfm3)`` shows nothing
  useful, but ``from timesfm3 import TimesFM3Forecaster, ModelConfig, ForecastOutput`` works (``timesfm3.torch.*`` is the
  real home; ``timesfm.TimesFM3Forecaster`` is a re-export). ``TimesFM3Evaluator`` exists but is an evaluation helper,
  not the inference entry point.
* ``TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu", cache_dir=...)`` loads
  ``config.json`` + ``model.safetensors`` (~1.2 GB) from the Hugging Face hub (ungated).
* ``predict_batch(contexts, horizon, past_only_covariates=None, past_future_covariates=None, return_quantiles=...,
  use_symmetric_averaging=..., make_positive=..., use_znorm=..., padding_mode=...)`` is a GENERATOR of ``ForecastOutput``
  (``.forecast`` = median, shape (H,); ``.quantiles`` shape (H, 9) = deciles 0.1..0.9, index 4 = median) for 1-D inputs.
  ``predict`` is the single-series convenience wrapper. The horizon is internally rounded up to a multiple of the 64-step
  output patch (stitching beyond that); the context is truncated to the last 15,360 points; shorter contexts are left
  padded with a mask. NaNs in a context are silently linearly interpolated INSIDE the library: this wrapper therefore
  refuses NaN histories (``nan_policy="error"``) so that nothing is filled without the caller knowing.
* Covariates: ``past_only_covariates`` (length = context) and ``past_future_covariates`` (length = context + horizon)
  as arrays shaped (n_cov, T).

LICENSE: weights are under the TimesFM Non-Commercial License v1.0 (research/evaluation only, no redistribution of
weights or derivatives, outputs may not be used commercially). Construction requires ``license_acknowledged=True``.
Weights are cached outside the repository (``$AXIOM_MODEL_CACHE`` or ``~/.cache/axiom_models``) and must never be
committed.

Not done: fine-tuning (the official LoRA example) was NOT attempted; nothing here is a fine-tuned model.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .baselines import LEVELS, MEDIAN_IDX, Forecaster, QuantileForecast

REPO_ID = "google/timesfm-3.0-pytorch"
MAX_CONTEXT = 15360
OUTPUT_PATCH = 64
LICENSE_NAME = "timesfm-non-commercial-license-v1.0"


def default_cache_dir() -> str:
    return os.environ.get("AXIOM_MODEL_CACHE", str(Path.home() / ".cache" / "axiom_models"))


def weights_available(cache_dir: str | None = None) -> bool:
    """True if the checkpoint is already in the local cache (no network)."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(REPO_ID, cache_dir=cache_dir or default_cache_dir(), local_files_only=True)
        return True
    except Exception:
        return False


class TimesFMForecaster(Forecaster):
    """Zero-shot TimesFM 3.0 forecaster. Median = point forecast; nine deciles from the model's quantile head.

    ``context_len`` truncates histories to the most recent points (<= 15,360). ``batch_size`` is the library's
    ``per_core_batch_size``. Quantiles are sorted (``sort_quantiles=True``): the raw head can cross.
    """

    name = "timesfm"
    min_len = 8

    def __init__(
        self,
        *,
        license_acknowledged: bool = False,
        cache_dir: str | None = None,
        device: str = "cpu",
        batch_size: int = 8,
        context_len: int | None = None,
        use_symmetric_averaging: bool = False,
        make_positive: bool = False,
        num_threads: int | None = None,
        local_files_only: bool = False,
        nan_policy: str = "error",
    ):
        if license_acknowledged is not True:
            raise PermissionError(
                f"TimesFM weights are under the {LICENSE_NAME} (non-commercial research use only; no redistribution "
                "of weights/derivatives). Pass license_acknowledged=True to confirm you accept it."
            )
        if context_len is not None and not (1 <= context_len <= MAX_CONTEXT):
            raise ValueError(f"context_len must be in [1, {MAX_CONTEXT}]")
        if nan_policy != "error":
            raise ValueError("only nan_policy='error' is supported (the library would interpolate silently)")
        super().__init__(window=context_len)
        self.cache_dir = cache_dir or default_cache_dir()
        self.device = device
        self.batch_size = batch_size
        self.use_symmetric_averaging = use_symmetric_averaging
        self.make_positive = make_positive
        self.num_threads = num_threads
        self.local_files_only = local_files_only
        self._model = None
        self.load_seconds: float | None = None

    # ------------------------------------------------------------------ model
    def _load(self):
        if self._model is None:
            import torch
            from timesfm3 import TimesFM3Forecaster

            if self.num_threads:
                torch.set_num_threads(int(self.num_threads))
            t0 = time.perf_counter()
            self._model = TimesFM3Forecaster.from_pretrained(
                REPO_ID,
                device=self.device,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                per_core_batch_size=self.batch_size,
            )
            self.load_seconds = time.perf_counter() - t0
            q = list(self._model.config.quantiles)
            if not np.allclose(q, LEVELS) or self._model.config.median_quantile_index != MEDIAN_IDX:
                raise RuntimeError(f"unexpected quantile head {q}")
        return self._model

    # ------------------------------------------------------------------ forecasting
    def forecast_batch(self, histories, H: int, past_only=None, past_future=None) -> list[QuantileForecast]:
        m = self._load()
        ctx = [self._prep(h).astype(np.float32) for h in histories]
        outs = list(
            m.predict_batch(
                ctx,
                horizon=H,
                past_only_covariates=past_only,
                past_future_covariates=past_future,
                return_quantiles=True,
                use_symmetric_averaging=self.use_symmetric_averaging,
                make_positive=self.make_positive,
            )
        )
        self.n_calls += len(ctx)
        res = []
        for o in outs:
            q = np.asarray(o.quantiles, float)
            if q.shape != (H, len(LEVELS)):
                raise RuntimeError(f"unexpected quantile shape {q.shape}")
            res.append(QuantileForecast(q[:, MEDIAN_IDX].copy(), q))
        return res

    def forecast(self, history, H: int, past_only=None, past_future=None) -> QuantileForecast:
        """Univariate forecast; optional covariates shaped (n_cov, len(history)) / (n_cov, len(history)+H).

        Covariates must be aligned with the (possibly truncated) history passed here; no NaNs allowed."""
        po = None if past_only is None else [np.asarray(past_only, np.float32)]
        pf = None if past_future is None else [np.asarray(past_future, np.float32)]
        return self.forecast_batch([history], H, po, pf)[0]


# ---------------------------------------------------------------------------------------------- verification
def verify_api(fc: TimesFMForecaster, seed: int = 0) -> dict:
    """Empirical checks of the output contract on a random walk (all recorded by the benchmark, none assumed)."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.standard_normal(600))
    H = 12
    f = fc.forecast(y[:512], H)
    out = {
        "point_shape": list(f.point.shape),
        "quantile_shape": list(f.quantiles.shape),
        "median_equals_point": bool(np.allclose(f.point, f.quantiles[:, MEDIAN_IDX])),
        "quantiles_sorted": bool(np.all(np.diff(f.quantiles, axis=1) >= 0)),
    }
    # context cap (tested on the LIBRARY: needs fc.window None): a longer context equals its last 15,360 points
    z = np.cumsum(rng.standard_normal(MAX_CONTEXT + 640))
    saved, fc.window = fc.window, None
    a = fc.forecast(z, 8).quantiles
    b = fc.forecast(z[-MAX_CONTEXT:], 8).quantiles
    fc.window = saved
    out["context_cap_15360_ok"] = bool(np.allclose(a, b, atol=1e-5))
    out["long_context_shape"] = list(a.shape)
    # horizons beyond the 64-step output patch
    out["horizon_130_shape"] = list(fc.forecast(y[:512], 130).quantiles.shape)
    # approximate affine equivariance (the model normalises its input): f(a*y+b) vs a*f(y)+b
    a_, b_ = 7.0, 1000.0
    g = fc.forecast(a_ * y[:512] + b_, H)
    out["affine_equivariance_max_rel_err"] = float(
        np.max(np.abs(g.quantiles - (a_ * f.quantiles + b_))) / (np.ptp(a_ * f.quantiles) + 1e-12)
    )
    # covariates change the output (past-future and past-only both accepted)
    t = np.arange(len(y[:512]) + H)
    pf = np.sin(t / 5.0)[None, :]
    po = np.sin(t[:512] / 5.0)[None, :]
    out["past_future_covariate_changes_forecast"] = bool(
        not np.allclose(fc.forecast(y[:512], H, past_future=pf).point, f.point)
    )
    out["past_only_covariate_changes_forecast"] = bool(
        not np.allclose(fc.forecast(y[:512], H, past_only=po).point, f.point)
    )
    return out


def measure_speed(fc: TimesFMForecaster, seed: int = 0, repeats: int = 3) -> dict:
    """Wall-clock seconds per call on this CPU (median of ``repeats`` after a warm-up), by (context, horizon, batch)."""
    rng = np.random.default_rng(seed)
    fc._load()
    rows = []
    for ctx, H, B in [(128, 12, 1), (360, 12, 1), (512, 12, 1), (512, 60, 1), (512, 12, 8), (2048, 12, 1), (15360, 12, 1)]:
        hist = [np.cumsum(rng.standard_normal(ctx)) for _ in range(B)]
        fc.forecast_batch(hist, H)  # warm-up
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fc.forecast_batch(hist, H)
            ts.append(time.perf_counter() - t0)
        sec = float(np.median(ts))
        rows.append({"context": ctx, "horizon": H, "batch": B, "seconds": sec, "seconds_per_series": sec / B})
    return {"rows": rows, "load_seconds": fc.load_seconds, "loadavg_1min": os.getloadavg()[0],
            "torch_threads": _torch_threads()}


def _torch_threads() -> int:
    import torch

    return torch.get_num_threads()


def measure_thread_scaling(fc: TimesFMForecaster, threads=(1, 2, 4), seed: int = 0) -> list[dict]:
    """Seconds for one batch of 8 series (context 360, horizon 12) at different torch thread counts, with the 1-min load
    average. On a shared/oversubscribed CPU, more threads can be catastrophically SLOWER (measured), so this is recorded."""
    import torch

    rng = np.random.default_rng(seed)
    fc._load()
    hist = [np.cumsum(rng.standard_normal(360)) for _ in range(8)]
    saved = torch.get_num_threads()
    out = []
    for t in threads:
        torch.set_num_threads(t)
        fc.forecast_batch(hist[:1], 12)  # warm-up
        t0 = time.perf_counter()
        fc.forecast_batch(hist, 12)
        out.append({"threads": t, "seconds_batch8": time.perf_counter() - t0, "loadavg_1min": os.getloadavg()[0]})
    torch.set_num_threads(saved)
    return out
