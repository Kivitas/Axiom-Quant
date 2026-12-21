import subprocess
import sys

import pytest

from axiom.decide import rhen_import as R


def _require_rhen():
    if not (R.RHEN_ROOT / "rhen").is_dir():
        pytest.skip("third_party/rhen submodule not initialized (run: git submodule update --init third_party/rhen)")


def test_load_rhen_version_and_no_shim_leak():
    _require_rhen()
    pytest.importorskip("torch")
    # run in a fresh interpreter so the check is not affected by other tests' imports
    code = (
        "from axiom.decide import rhen_import as R\n"
        "m = R.load_rhen()\n"
        "from axiom.decide.rhen_import import RHEN_ROOT\n"
        "import sys\n"
        "assert m.__version__ == R.EXPECTED_VERSION\n"
        "assert str(RHEN_ROOT) not in sys.path, 'path must be removed after import'\n"
        "assert R.leaked_shims() == [], R.leaked_shims()\n"
        "e = R.load_rhen('research.train')\n"
        "assert hasattr(e, 'Trainer')\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_submodule_is_pinned_to_the_audited_commit():
    _require_rhen()
    head = (R.RHEN_ROOT / ".git").exists()
    assert head
    out = subprocess.run(
        ["git", "-C", str(R.RHEN_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert out == R.EXPECTED_COMMIT
