"""Build the number-bound papers from papers/specs/*.json into papers/out/<id>/ (tex, md, html, audit file).

Usage:  PYTHONPATH=. .venv/bin/python scripts/build_papers.py [spec ...] [--results-dir DIR] [--no-compile]
Exit code 1 (with every problem listed) if a placeholder is unresolved, a record is missing/stale/quick, or prose
contains a hand-typed number.  Idempotent: rebuilding from unchanged records is byte-identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from axiom.paper.build import BuildError, PaperBuilder, try_compile

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("specs", nargs="*", help="spec JSON files (default: all in papers/specs)")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--require-code-version", default=None, help="fail on records from another commit (prefix)")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args(argv)
    specs = [Path(s) for s in a.specs] or sorted((ROOT / "papers" / "specs").glob("*.json"))
    bad = 0
    for sp in specs:
        b = PaperBuilder(sp, results_dir=a.results_dir, out_dir=a.out_dir, expected_code_version=a.require_code_version)
        try:
            b.build()
        except BuildError as e:
            bad += 1
            print(f"[FAIL] {sp.name}\n{e}", file=sys.stderr)
            continue
        status = "" if a.no_compile else "; " + try_compile(b.out_dir / f"{b.pid}.tex")
        print(
            f"[ok] {sp.name} -> {b.out_dir.relative_to(ROOT) if b.out_dir.is_relative_to(ROOT) else b.out_dir}{status}"
        )
        if b.unavailable:
            for n, why in sorted(b.unavailable.items()):
                print(f"     optional record {n} unavailable: {why}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
