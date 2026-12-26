"""Check an installation: start the app as a user would, load a small file and run one analysis in a worker process.

Run it with the Python of the virtual environment: ``python scripts/check_install.py``. It needs the ``app`` extra, uses a free
port and a temporary ``AXIOM_HOME``, makes no network calls outside this machine, and stops the app when it ends.
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import numpy as np
import pandas as pd


def sample_csv(n: int = 300) -> bytes:
    """A random walk: it only has to be loadable, it is not market data."""
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, n)))
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "close": close}).to_csv(index=False).encode("utf-8")


def check(base: str, proc: subprocess.Popen, wait_s: float = 120) -> None:
    with httpx.Client(base_url=base, timeout=180, trust_env=False) as c:
        deadline = time.monotonic() + wait_s
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"the app stopped with exit code {proc.returncode}")
            try:
                version = c.get("/api/health").raise_for_status().json()
                break
            except httpx.TransportError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"the app did not answer within {wait_s:.0f} s") from None
                time.sleep(0.5)
        print(f"ok  app started: {version}")
        assert "<html" in c.get("/").raise_for_status().text.lower(), "the page is missing"
        print("ok  page served")
        up = c.post("/api/uploads", files={"file": ("sample.csv", sample_csv())}).raise_for_status().json()
        assert up["rows"] == 300, up
        print("ok  CSV loaded: 300 rows")
        body = {"dataset_id": up["dataset_id"], "column": "close"}
        c.post("/api/analyses/describe/run", json=body).raise_for_status()
        print("ok  analysis ran in a worker process")


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port), "--log-level", "warning"],
                                env={**os.environ, "AXIOM_HOME": home})
        try:
            check(f"http://127.0.0.1:{port}", proc)
        except Exception as e:  # noqa: BLE001  any failure is the answer to this check
            print(f"FAILED  {type(e).__name__}: {e}")
            return 1
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    print("The installation works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
