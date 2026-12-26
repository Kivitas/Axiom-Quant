"""Fail when the main documentation has drifted from the code.

Checks: (1) numbers of analyses, simulators and provider adapters stated in README.md, docs/APP_API.md and docs/OPERATIONS.md
equal the registries; (2) every ``/api`` route of the app is in docs/APP_API.md and every route documented there exists;
(3) relative links in the main documents point at files that exist.

Assumptions: a count is written as digits ("57 analyses", "21 total simulators"); a route is written ``METHOD /path``, with the
shorthands ``GET``/``DELETE /path``, ``METHOD .../last-segment`` and a bare backticked method (same path as the one before it on
the line).  Anchors and external links are not checked.  Run from anywhere: ``python scripts/check_docs.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
COUNT_DOCS = ("README.md", "docs/APP_API.md", "docs/OPERATIONS.md")
API_DOC = "docs/APP_API.md"
LINK_DOCS = ("*.md", "docs/*.md", "engine/README.md")

_COUNT = re.compile(r"(?<![\w.,])(\d+)\s+(?:(?:total|research|registered|built-in|market-data|market|data)\s+)*"
                    r"(analyses|simulators|provider\s+adapters|providers|adapters)\b(?!\s+at\s+a\s+time)", re.I)
_METHOD = r"(?:GET|POST|PUT|PATCH|DELETE)"
_ROUTE = re.compile(rf"(?P<tick>`)?\b(?P<methods>{_METHOD}\b(?:`?\s*/\s*`?{_METHOD}\b)*)(?P<close>`)?"
                    r"(?:[ \t]+(?P<path>(?:\.\.\.)?/[^\s`?]*))?")
_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|\b(?:href|src)=\"([^\"]+)\"")


def count_errors(name: str, text: str, want: dict[str, int]) -> list[str]:
    """One message per stated count that differs from ``want`` (keys: analyses, simulators, providers)."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for m in _COUNT.finditer(line):
            noun = m.group(2).lower()
            key = "providers" if noun.endswith(("adapters", "providers")) else noun
            if int(m.group(1)) != want[key]:
                out.append(f"{name}:{i}: says '{m.group(0)}', the registry has {want[key]} {key}")
    return out


def _norm(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path.rstrip(".,;:)|")).rstrip("/")


def documented_routes(text: str) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """``(written in full, implied by a bare backticked method)`` as sets of ``(METHOD, path with {} parameters)``."""
    full: set[tuple[str, str]] = set()
    implied: set[tuple[str, str]] = set()
    for line in text.splitlines():
        last = ""
        for m in _ROUTE.finditer(line):
            methods, path = re.findall(_METHOD, m["methods"]), m["path"]
            if path and path.startswith("...") and last:
                path = last.rsplit("/", 1)[0] + path[3:]
            if path and path.startswith("/api/") and not path.rstrip(".,;:)").endswith("..."):
                last = _norm(path)
                full.update((v, last) for v in methods)
            elif not path and last and m["tick"] and m["close"]:
                implied.update((v, last) for v in methods)
    return full, implied


def route_errors(app_routes: set[tuple[str, str]], text: str) -> list[str]:
    full, implied = documented_routes(text)
    have = {(m, _norm(p)) for m, p in app_routes}
    return ([f"{API_DOC}: app route {m} {p} is not documented" for m, p in sorted(have - full - implied)]
            + [f"{API_DOC}: documented route {m} {p} does not exist in the app" for m, p in sorted(full - have)])


def link_errors(root: Path, files: list[Path]) -> list[str]:
    out = []
    for f in files:
        fenced = False
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith(("```", "~~~")):
                fenced = not fenced
                continue
            if fenced:
                continue
            for m in _LINK.finditer(re.sub(r"`[^`]*`", "", line)):
                url = m.group(1) or m.group(2)
                if re.match(r"[a-z][a-z0-9+.-]*:|//|#", url, re.I):
                    continue
                target = unquote(url.split("#")[0].split("?")[0])
                base = root if target.startswith("/") else f.parent
                if not (base / target.lstrip("/")).exists():
                    out.append(f"{f.relative_to(root).as_posix()}:{i}: broken link {url}")
    return out


def registry() -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Counts and HTTP routes of the code in this checkout."""
    sys.path.insert(0, str(ROOT))
    try:
        from axiom.app.analyses import ANALYSES
        from axiom.app.server import create_app
        from axiom.app.simlab import SIMULATORS
        from axiom.data.providers import PROVIDERS
    finally:
        sys.path.remove(str(ROOT))
    counts = {"analyses": len(ANALYSES), "simulators": len(SIMULATORS), "providers": len(PROVIDERS)}
    paths = create_app().openapi()["paths"]
    return counts, {(m.upper(), p) for p, ops in paths.items() if p.startswith("/api/") for m in ops}


def check(root: Path) -> list[str]:
    counts, routes = registry()
    out: list[str] = []
    for name in COUNT_DOCS:
        path = root / name
        if not path.is_file():
            out.append(f"{name}: file is missing")
            continue
        out += count_errors(name, path.read_text(encoding="utf-8"), counts)
    if (root / API_DOC).is_file():
        out += route_errors(routes, (root / API_DOC).read_text(encoding="utf-8"))
    return out + link_errors(root, sorted({f for pattern in LINK_DOCS for f in root.glob(pattern)}))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    errors = check(Path(args[0]).resolve() if args else ROOT)
    for e in errors:
        print(e)
    print(f"check_docs: {len(errors)} problem(s)" if errors else "check_docs: documentation matches the code")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
