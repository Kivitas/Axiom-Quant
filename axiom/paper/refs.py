"""Reference grammar for number-bound papers: ``rec:NAME.path|filter|...|format``.

A *reference* names a value inside a recorded run (``benchmarks/results/NAME.json`` as loaded by
``axiom.core.registry.load_run``).  Grammar::

    ref     := "rec:" NAME path ("|" filter)*
    path    := ( "." IDENT | "[" INT "]" | "[*]" | "[" QUOTED "]" )*
    QUOTED  := '"' chars '"'          (use for keys that contain dots, pipes or spaces)

``[*]`` maps the rest of the path over a list (or over the values of a dict) and yields a list.
Filters reduce / transform: ``len sum min max mean count_true all any abs round maxkey minkey count:X endswith:S div:REF sub:REF``;
the last filter may be a format: ``sigN fixN sciN pctN bpN int str``.  A float that reaches the output without a
format is an error (no accidental full-precision digits in prose).

Everything here is pure: no I/O besides what the caller passes in as ``fetch(name) -> record``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

IDENT = re.compile(r"[A-Za-z0-9_\-]+")
NAME = re.compile(r"[A-Za-z0-9_]+")


class RefError(Exception):
    """A reference could not be parsed or resolved."""


def split_top(s: str, seps: str) -> list[str]:
    """Split ``s`` on any char in ``seps`` that is outside quotes and brackets."""
    out, cur, depth, quote = [], [], 0, False
    for ch in s:
        if ch == '"':
            quote = not quote
        elif not quote and ch == "[":
            depth += 1
        elif not quote and ch == "]":
            depth -= 1
        if not quote and depth == 0 and ch in seps:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def parse_path(s: str) -> list[Any]:
    """Parse ``.a[0]["x.y"][*]`` into steps: str key, int index, or the sentinel ``"*"`` as ('*',)."""
    steps: list[Any] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == ".":
            m = IDENT.match(s, i + 1)
            if not m:
                raise RefError(f"bad path {s!r} at {i}")
            steps.append(m.group(0))
            i = m.end()
        elif c == "[":
            j = i + 1
            if s.startswith('"', j):
                k = s.find('"', j + 1)
                if k < 0 or s[k + 1 : k + 2] != "]":
                    raise RefError(f"unterminated quoted key in {s!r}")
                steps.append(s[j + 1 : k])
                i = k + 2
            else:
                k = s.find("]", j)
                if k < 0:
                    raise RefError(f"unterminated [ in {s!r}")
                tok = s[j:k]
                if tok == "*":
                    steps.append(("*",))
                elif re.fullmatch(r"-?\d+", tok):
                    steps.append(int(tok))
                else:
                    raise RefError(f"bad index {tok!r} in {s!r}")
                i = k + 1
        else:
            raise RefError(f"bad path {s!r} at {i}")
    return steps


def parse_ref(text: str) -> tuple[str, list[Any], list[str]]:
    """Return (record name, path steps, filters) for ``rec:NAME.path|f1|f2``."""
    text = text.strip()
    if not text.startswith("rec:"):
        raise RefError(f"not a record reference: {text!r}")
    parts = split_top(text[4:], "|")
    head, filters = parts[0], [p.strip() for p in parts[1:]]
    m = NAME.match(head)
    if not m:
        raise RefError(f"no record name in {text!r}")
    return m.group(0), parse_path(head[m.end() :]), filters


def walk(obj: Any, steps: list[Any], where: str = "") -> Any:
    """Follow ``steps`` through nested dict/list; ``("*",)`` maps over the remainder."""
    for n, st in enumerate(steps):
        if isinstance(st, tuple):  # wildcard
            rest = steps[n + 1 :]
            items = list(obj.values()) if isinstance(obj, dict) else list(obj)
            return [walk(it, rest, where) for it in items]
        try:
            if isinstance(st, int):
                obj = obj[st]
            elif isinstance(obj, dict):
                obj = obj[st]
            else:
                raise KeyError(st)
        except (KeyError, IndexError, TypeError) as e:
            raise RefError(f"path step {st!r} not found{' in ' + where if where else ''}: {e!r}") from None
    return obj


def _flat(v: Any) -> list[Any]:
    if isinstance(v, dict):
        v = list(v.values())
    if not isinstance(v, list):
        return [v]
    out: list[Any] = []
    for x in v:
        out.extend(_flat(x) if isinstance(x, (list, dict)) else [x])
    return out


def sig(x: float, n: int) -> str:
    """Round to n significant figures and print without exponent unless extreme."""
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    mag = math.floor(math.log10(abs(x)))
    if -4 <= mag < 7:
        r = round(x, n - 1 - mag)
        dec = max(0, n - 1 - mag)
        return f"{r:.{dec}f}"
    m, e = f"{x:.{n - 1}e}".split("e")
    return f"{m}e{int(e)}"


def apply_format(v: Any, fmt: str) -> str:
    m = re.fullmatch(r"(sig|fix|sci|pct|bp)(\d+)", fmt)
    if m:
        kind, n = m.group(1), int(m.group(2))
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RefError(f"format {fmt} needs a number, got {v!r}")
        x = float(v)
        if kind == "sig":
            return sig(x, n)
        if kind == "fix":
            return f"{x:.{n}f}"
        if kind == "sci":
            mant, e = f"{x:.{n}e}".split("e")
            return f"{mant}e{int(e)}"
        if kind == "pct":
            return f"{100 * x:.{n}f}%"
        return f"{1e4 * x:.{n}f} bp"
    if fmt == "int":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RefError(f"format int needs a number, got {v!r}")
        if float(v) != round(float(v)):
            raise RefError(f"format int on non-integer {v!r}")
        return str(int(round(float(v))))
    if fmt == "str":
        return str(v)
    raise RefError(f"unknown format {fmt!r}")


_FORMAT = re.compile(r"(sig|fix|sci|pct|bp)\d+|int|str")


def apply_filters(v: Any, filters: list[str], fetch_path: Callable[[str], Any]) -> tuple[Any, str | None]:
    """Apply reducers/transforms; return (value, trailing format or None)."""
    fmt = None
    for n, f in enumerate(filters):
        if _FORMAT.fullmatch(f):
            if n != len(filters) - 1:
                raise RefError(f"format {f!r} must be the last filter")
            fmt = f
            continue
        name, _, arg = f.partition(":")
        if name == "len":
            v = len(v)
        elif name in ("sum", "min", "max", "mean"):
            xs = [x for x in _flat(v)]
            if not xs or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in xs):
                raise RefError(f"{name} needs a non-empty numeric collection")
            v = {"sum": sum, "min": min, "max": max, "mean": lambda a: sum(a) / len(a)}[name](xs)
        elif name == "count_true":
            v = sum(1 for x in _flat(v) if x is True)
        elif name == "all":
            v = all(bool(x) for x in _flat(v))
        elif name == "any":
            v = any(bool(x) for x in _flat(v))
        elif name == "round":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise RefError(f"round needs a finite number, got {v!r}")
            v = int(round(v))
        elif name == "endswith":
            v = str(v).endswith(arg)
        elif name == "abs":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise RefError(f"abs needs a number, got {v!r}")
            v = abs(v)
        elif name == "count":
            v = sum(1 for x in _flat(v) if str(x) == arg)
        elif name in ("maxkey", "minkey"):
            if not isinstance(v, dict) or not v:
                raise RefError(f"{name} needs a non-empty dict of numbers")
            try:
                v = (max if name == "maxkey" else min)(v, key=lambda k: v[k])
            except TypeError as e:
                raise RefError(f"{name} failed: {e}") from None
        elif name in ("div", "sub"):
            other = fetch_path(arg)
            try:
                v = v / other if name == "div" else v - other
            except (TypeError, ZeroDivisionError) as e:
                raise RefError(f"{name} failed: {e}") from None
        else:
            raise RefError(f"unknown filter {f!r}")
    return v, fmt


def evaluate(text: str, fetch: Callable[[str], dict], *, require_format: bool = True) -> tuple[Any, str]:
    """Resolve ``rec:...`` to (raw value, rendered string).  ``fetch(name)`` returns the loaded record."""
    name, steps, filters = parse_ref(text)
    rec = fetch(name)

    def fetch_path(arg: str) -> Any:
        n2, s2, f2 = parse_ref(arg if arg.startswith("rec:") else "rec:" + arg)
        if f2:
            raise RefError("div/sub arguments take a bare path (no filters)")
        return walk(fetch(n2), s2, f"{n2}")

    v = walk(rec, steps, name)
    v, fmt = apply_filters(v, filters, fetch_path)
    if fmt is None:
        if isinstance(v, float):
            if require_format:
                raise RefError(f"unformatted float in {text!r}: add a format such as |sig3")
        elif isinstance(v, (list, dict)):
            if require_format:
                raise RefError(f"{text!r} resolves to a {type(v).__name__}; reduce it or index into it")
        return v, str(v)
    return v, apply_format(v, fmt)
