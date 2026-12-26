"""Number-bound paper builder.

A paper is a LaTeX-subset template (``papers/templates/*.tex.tmpl``, prose and structure only, no results) plus a
JSON spec (``papers/specs/*.json``: which records, figures, tables and whitelisted constants it may use).  The builder

* loads every declared record through ``axiom.core.registry.load_run`` and refuses missing, ``quick``, dirty or
  pin-mismatched records,
* resolves every ``{{rec:NAME.path|fmt}}`` placeholder (unresolved or unformatted -> build error),
* switches prose on bound comparisons (``{{if A > B}}...{{else}}...{{endif}}``) so the text cannot contradict data,
* lints all remaining prose for hand-typed numbers (``axiom.paper.lint``),
* renders ``.tex`` (compile optional), ``.md`` and ``.html`` deterministically (no timestamps), plus an audit file
  listing every bound value.

Directives (all inside ``{{ }}``)::

    rec:NAME.path|filters|fmt     bound value            fig:ID  tab:ID   figure / table block
    if COND / elif COND / else / endif                    figref:ID tabref:ID  "Figure N" / "Table N"
    unv:text                      literature claim, rendered with an UNVERIFIED marker
    hook:NAME                     Python hook (axiom.paper.hooks) returning plain text from bound data
    cite:KEY   references         bibliography (entries flagged verified or UNVERIFIED)
    provenance                    table of every record used (run id, code version, data class, seed)
    meta:run_id:NAME  meta:code:NAME  meta:data:NAME

COND is ``exists rec:NAME`` | ``OPERAND OP OPERAND`` | ``OPERAND`` joined by `` and ``; OPERAND is ``rec:...``, ``val:HOOK`` (a Python value from hooks.py), a
number or a 'string'; OP in ``> < >= <= == !=``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from axiom.core import paths
from axiom.core.registry import RESULTS_DIR, load_run

from . import hooks as hooks_mod
from .convert import md_to_html, tex_to_md
from .lint import Violation, lint_text
from .refs import RefError, evaluate, parse_ref, split_top

ROOT = Path(__file__).resolve().parents[2]
UNVERIFIED = "UNVERIFIED"
_DIRECTIVE = re.compile(r"\{\{(.*?)\}\}", re.S)
_OPS = (">=", "<=", "==", "!=", ">", "<")


class BuildError(Exception):
    """The paper cannot be built honestly; the message lists every problem found."""


# ----------------------------------------------------------------------------------------------- parsing
@dataclass
class Node:
    kind: str  # text | expr | if
    text: str = ""
    branches: list[tuple[str | None, list[Node]]] = field(default_factory=list)
    line: int = 0


def parse_template(src: str) -> list[Node]:
    """Template text -> node tree.  Structure errors (unbalanced if/endif) raise BuildError."""
    root: list[Node] = []
    stack: list[tuple[Node, list[Node]]] = []  # (if node, current branch list)
    cur = root
    pos = 0

    def line_of(p: int) -> int:
        return src.count("\n", 0, p) + 1

    for m in _DIRECTIVE.finditer(src):
        if m.start() > pos:
            cur.append(Node("text", src[pos : m.start()], line=line_of(pos)))
        d = m.group(1).strip()
        head = d.split(None, 1)[0] if d else ""
        if head == "if":
            node = Node("if", line=line_of(m.start()))
            body: list[Node] = []
            node.branches.append((d[2:].strip(), body))
            cur.append(node)
            stack.append((node, body))
            cur = body
        elif head in ("elif", "else"):
            if not stack:
                raise BuildError(f"line {line_of(m.start())}: {head} without if")
            node = stack[-1][0]
            body = []
            node.branches.append((d[4:].strip() if head == "elif" else None, body))
            stack[-1] = (node, body)
            cur = body
        elif head == "endif":
            if not stack:
                raise BuildError(f"line {line_of(m.start())}: endif without if")
            stack.pop()
            cur = stack[-1][1] if stack else root
        else:
            cur.append(Node("expr", d, line=line_of(m.start())))
        pos = m.end()
        # a control directive alone on its line leaves no blank line behind
        if (
            head in ("if", "elif", "else", "endif")
            and src[pos : pos + 1] == "\n"
            and (m.start() == 0 or src[m.start() - 1] == "\n")
        ):
            pos += 1
    if stack:
        raise BuildError(f"line {stack[-1][0].line}: if without endif")
    if pos < len(src):
        cur.append(Node("text", src[pos:], line=line_of(pos)))
    return root


def walk_nodes(nodes: list[Node]):
    for n in nodes:
        yield n
        if n.kind == "if":
            for _, body in n.branches:
                yield from walk_nodes(body)


def esc_tex(s: str) -> str:
    """Escape plain text for LaTeX."""
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    s = "".join(rep.get(c, c) for c in s)
    return (
        s.replace("^", r"\^{}")
        .replace("~", r"\textasciitilde{}")
        .replace("<", r"\ensuremath{<}")
        .replace(">", r"\ensuremath{>}")
    )


# ------------------------------------------------------------------------------------------------ builder
class PaperBuilder:
    def __init__(
        self,
        spec_path: Path,
        results_dir: Path | None = None,
        figures_dir: Path | None = None,
        out_dir: Path | None = None,
        template_dir: Path | None = None,
        expected_code_version: str | None = None,
    ):
        if not (figures_dir and out_dir and template_dir):
            paths.require_checkout(ROOT, "building a paper with the default folders")
        self.spec_path = Path(spec_path)
        self.spec: dict[str, Any] = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.pid: str = self.spec["id"]
        self.results_dir = Path(results_dir) if results_dir else RESULTS_DIR
        self.figures_dir = Path(figures_dir) if figures_dir else ROOT / "docs" / "figures"
        self.out_dir = (Path(out_dir) if out_dir else ROOT / "papers" / "out") / self.pid
        self.template_dir = Path(template_dir) if template_dir else ROOT / "papers" / "templates"
        self.expected_code_version = expected_code_version
        self.recs: dict[str, dict] = {}
        self.unavailable: dict[str, str] = {}
        self.used: set[str] = set()
        self.bound: dict[str, str] = {}
        self.nums: dict[str, int] = {}
        self.mode = "tex"
        self._tok: dict[str, str] = {}
        self.errors: list[str] = []
        self.p_allowed = {str(x) for x in self.spec.get("allowed_prose_numbers", [])}
        self.m_allowed = {str(x) for x in self.spec.get("allowed_math_numbers", [])}
        self.w_allowed = {x.lower() for x in self.spec.get("allowed_words", [])}

    # ---- records
    def load_records(self) -> None:
        for name, cfg in self.spec["records"].items():
            try:
                rec = load_run(name, self.results_dir)
                self._check_record(name, rec, cfg)
                self.recs[name] = rec
            except (FileNotFoundError, BuildError) as e:
                msg = str(e)
                if cfg.get("optional"):
                    self.unavailable[name] = msg
                else:
                    self.errors.append(f"record {name!r}: {msg}")

    def _check_record(self, name: str, rec: dict, cfg: dict) -> None:
        cv = str(rec.get("code_version", ""))
        conf = rec.get("config", {}) or {}
        met = rec.get("metrics", {}) or {}
        if conf.get("quick") is True or met.get("quick") is True or "_quick" in name:
            raise BuildError("record is a quick/smoke run, not a full run")
        if cv == "unversioned":
            raise BuildError("record is unversioned (no git code version recorded)")
        if cv.endswith("+dirty") and not cfg.get("allow_dirty"):
            raise BuildError(
                f"stale: recorded from a dirty working tree ({cv[:12]}+dirty); rerun it or set allow_dirty"
            )
        if cfg.get("run_id") and rec.get("run_id") != cfg["run_id"]:
            raise BuildError(f"stale: run_id {rec.get('run_id')} != pinned {cfg['run_id']}")
        if cfg.get("code_version") and not cv.startswith(cfg["code_version"]):
            raise BuildError(f"stale: code_version {cv[:12]} does not match pinned {cfg['code_version']}")
        if self.expected_code_version and not cv.startswith(self.expected_code_version.removesuffix("+dirty")):
            raise BuildError(f"stale: code_version {cv[:12]} != required {self.expected_code_version[:12]}")

    def fetch(self, name: str) -> dict:
        if name not in self.spec["records"]:
            raise RefError(f"record {name!r} is not declared in the spec")
        if name in self.unavailable:
            raise RefError(f"optional record {name!r} unavailable ({self.unavailable[name]})")
        if name not in self.recs:
            raise RefError(f"record {name!r} not loaded")
        self.used.add(name)
        return self.recs[name]

    # ---- value helpers (also used by hooks)
    def get(self, ref: str) -> Any:
        """Raw value of a ``rec:`` reference (hooks and conditions)."""
        return evaluate(ref if ref.startswith("rec:") else "rec:" + ref, self.fetch, require_format=False)[0]

    def fmt(self, ref: str) -> str:
        return evaluate(ref if ref.startswith("rec:") else "rec:" + ref, self.fetch)[1]

    def exists(self, name: str) -> bool:
        if name not in self.spec["records"]:
            raise RefError(f"record {name!r} is not declared in the spec")
        return name in self.recs

    # ---- conditions
    def _operand(self, s: str) -> Any:
        s = s.strip()
        if s.startswith("rec:"):
            v = self.get(s)
            if v is None:
                raise RefError(f"None value in condition operand {s!r}")
            return v
        if s.startswith("val:"):
            if s[4:] not in hooks_mod.VALUES:
                raise RefError(f"unknown value hook {s[4:]!r}")
            return hooks_mod.VALUES[s[4:]](self)
        if len(s) >= 2 and s[0] == s[-1] == "'":
            return s[1:-1]
        try:
            return float(s)
        except ValueError:
            raise RefError(f"bad condition operand {s!r}") from None

    def _find_op(self, s: str) -> tuple[int, str] | None:
        depth, quote = 0, None
        i = 0
        while i < len(s):
            c = s[i]
            if quote:
                if c == quote:
                    quote = None
            elif c in "\"'":
                quote = c
            elif c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
            elif depth == 0:
                for op in _OPS:
                    if s.startswith(op, i):
                        return i, op
            i += 1
        return None

    _AND_SPLIT = re.compile(r"\s+and\s+(?=(?:rec:|val:|exists|'|[-0-9]))")

    def cond(self, expr: str) -> bool:
        for part in [p for p in self._AND_SPLIT.split(expr.strip())]:
            part = part.strip()
            if part.startswith("exists "):
                nm = part[7:].strip()
                nm = nm[4:] if nm.startswith("rec:") else nm
                if not self.exists(nm):
                    return False
                continue
            hit = self._find_op(part)
            if hit is None:
                if not bool(self._operand(part)):
                    return False
                continue
            i, op = hit
            a, b = self._operand(part[:i]), self._operand(part[i + len(op) :])
            ok = {
                ">": lambda x, y: x > y,
                "<": lambda x, y: x < y,
                ">=": lambda x, y: x >= y,
                "<=": lambda x, y: x <= y,
                "==": lambda x, y: x == y,
                "!=": lambda x, y: x != y,
            }[op](a, b)
            if not ok:
                return False
        return True

    # ---- static validation of all branches
    def validate_tree(self, nodes: list[Node], where: str) -> None:
        for n in walk_nodes(nodes):
            if n.kind == "if":
                for c, _ in n.branches:
                    if c is None:
                        continue
                    for part in self._AND_SPLIT.split(c.strip()):
                        for tok in _scan_refs(part):
                            self._check_ref_syntax(tok, f"{where}:{n.line}")
                        for nm in re.findall(r"val:(\w+)", part):
                            if nm not in hooks_mod.VALUES:
                                self.errors.append(f"{where}:{n.line}: unknown value hook {nm!r}")
            elif n.kind == "expr":
                self._check_expr_syntax(n.text, f"{where}:{n.line}")

    def _check_ref_syntax(self, ref: str, where: str) -> None:
        try:
            name, _, _ = parse_ref(ref)
            if name not in self.spec["records"]:
                raise RefError(f"record {name!r} is not declared in the spec")
        except RefError as e:
            self.errors.append(f"{where}: {e}")

    def _check_expr_syntax(self, d: str, where: str) -> None:
        kind, _, arg = d.partition(":")
        spec = self.spec
        if d.startswith("rec:"):
            self._check_ref_syntax(d, where)
        elif kind in ("fig", "figref") and arg not in spec.get("figures", {}):
            self.errors.append(f"{where}: unknown figure {arg!r}")
        elif kind in ("tab", "tabref") and arg not in spec.get("tables", {}):
            self.errors.append(f"{where}: unknown table {arg!r}")
        elif kind == "val" and arg not in hooks_mod.VALUES:
            self.errors.append(f"{where}: unknown value hook {arg!r}")
        elif kind == "hook" and arg not in hooks_mod.HOOKS:
            self.errors.append(f"{where}: unknown hook {arg!r}")
        elif kind == "cite" and arg not in {r["key"] for r in spec.get("references", [])}:
            self.errors.append(f"{where}: unknown reference {arg!r}")
        elif kind == "meta":
            parts = arg.split(":")
            if len(parts) != 2 or parts[0] not in ("run_id", "code", "data") or parts[1] not in spec["records"]:
                self.errors.append(f"{where}: bad meta directive {d!r}")
        elif kind not in ("fig", "figref", "tab", "tabref", "hook", "val", "cite", "meta", "unv") and d not in (
            "references",
            "provenance",
        ):
            self.errors.append(f"{where}: unknown directive {{{{{d}}}}}")

    # ---- lint
    def lint_tree(self, nodes: list[Node], where: str, plain: bool = False) -> list[Violation]:
        out: list[Violation] = []
        for n in walk_nodes(nodes):
            if n.kind == "text":
                out += lint_text(
                    n.text, f"{where}:{n.line}", self.p_allowed, self.m_allowed, self.w_allowed, plain=plain
                )
            elif n.kind == "expr" and n.text.startswith("unv:"):
                out += lint_text(
                    n.text[4:], f"{where}:{n.line}", self.p_allowed, self.m_allowed, self.w_allowed, plain=plain
                )
        return out

    # ---- rendering
    def _out(self, plain: str) -> str:
        """A plain-text fragment in the current mode (escaped for tex; tokenised for md)."""
        if self.mode == "tex":
            return esc_tex(plain)
        return plain

    def _token(self, md_text: str) -> str:
        k = f"\ue000{len(self._tok)}\ue001"
        self._tok[k] = md_text
        return k

    def render(self, nodes: list[Node], static_tex: bool) -> str:
        parts: list[str] = []
        for n in nodes:
            if n.kind == "text":
                if self.mode == "tex":
                    parts.append(n.text if static_tex else esc_tex(n.text))
                else:
                    parts.append(n.text)
            elif n.kind == "if":
                for c, body in n.branches:
                    try:
                        take = True if c is None else self.cond(c)
                    except RefError as e:
                        raise BuildError(f"line {n.line}: condition {c!r}: {e}") from None
                    if take:
                        parts.append(self.render(body, static_tex))
                        break
            else:
                try:
                    parts.append(self.expr(n.text, static_tex))
                except RefError as e:
                    raise BuildError(f"line {n.line}: {{{{{n.text}}}}}: {e}") from None
        return "".join(parts)

    def expr(self, d: str, static_tex: bool) -> str:
        kind, _, arg = d.partition(":")
        if d.startswith("rec:"):
            raw, s = evaluate(d, self.fetch)
            if raw is None:
                raise RefError("value is None")
            self.bound[d] = s
            return self._wrap(s)
        if kind == "unv":
            if self.mode == "tex":
                return arg + r"\,\textsuperscript{\textbf{[" + UNVERIFIED + "]}}"
            return self._token(arg + f" **[{UNVERIFIED}]**")
        if kind == "val":
            v = hooks_mod.VALUES[arg](self)
            if not isinstance(v, int) or isinstance(v, bool):
                raise RefError(f"val:{arg} must be an int to be printed, got {v!r}")
            self.bound[d] = str(v)
            return self._wrap(str(v))
        if kind == "hook":
            s = hooks_mod.HOOKS[arg](self)
            self.bound[d] = s
            return self._wrap(s)
        if kind == "meta":
            what, name = arg.split(":")
            rec = self.fetch(name)
            if what == "run_id":
                s = rec["run_id"]
            elif what == "code":
                s = rec["code_version"][:10] + ("+dirty" if rec["code_version"].endswith("+dirty") else "")
            else:
                s = "simulated (synthetic)" if rec["provenance"].get("synthetic") else "real (pinned public data)"
            self.bound[d] = s
            return self._wrap(s)
        if kind == "figref":
            return self._wrap(f"Figure {self.nums.get('fig:' + arg, '?')}", tex=f"Figure~\\ref{{fig:{arg}}}")
        if kind == "tabref":
            return self._wrap(f"Table {self.nums.get('tab:' + arg, '?')}", tex=f"Table~\\ref{{tab:{arg}}}")
        if kind == "cite":
            ref = next(r for r in self.spec["references"] if r["key"] == arg)
            mark = "" if ref.get("verified") else " " + UNVERIFIED
            return self._wrap(f"[{arg}{mark}]")
        if kind == "fig":
            return self.figure(arg)
        if kind == "tab":
            return self.table(arg)
        if d == "references":
            return self.references()
        if d == "provenance":
            return self.provenance()
        raise RefError(f"unknown directive {d!r}")

    def _wrap(self, plain: str, tex: str | None = None) -> str:
        if self.mode == "tex":
            return tex if tex is not None else esc_tex(plain)
        return self._token(plain)

    def _num(self, key: str) -> int:
        if key not in self.nums:
            self.nums[key] = 1 + sum(1 for k in self.nums if k.split(":")[0] == key.split(":")[0])
        return self.nums[key]

    def _plain(self, template: str, where: str, subs: dict | None = None) -> str:
        """Render a spec-supplied plain string (caption / cell) and return a mode-safe plain fragment."""
        template = _subst(template, subs)
        out = self.render(parse_template(template), static_tex=False)
        if self.mode == "md":
            for k, v in self._tok.items():
                out = out.replace(k, v)
        return out

    def figure(self, fid: str) -> str:
        f = self.spec["figures"][fid]
        n = self._num("fig:" + fid)
        path = self.figures_dir / f["file"]
        if not path.exists():
            raise RefError(f"figure file missing: {path}")
        rec = self.fetch(f["record"])
        try:
            rel = os.path.relpath(path, self.out_dir).replace(os.sep, "/")
        except ValueError:  # Windows: the output is on another drive
            rel = Path(path).resolve().as_posix()
        cap = self._plain(f["caption"], f"figure {fid}")
        src = (
            f"Source: record {f['record']}, run {rec['run_id']}, code {rec['code_version'][:10]}"
            f"{'+dirty' if rec['code_version'].endswith('+dirty') else ''}; "
            f"{'simulated data' if rec['provenance'].get('synthetic') else 'real pinned public data'}; "
            f"figure file {f['file']} carries its own provenance footer."
        )
        if self.mode == "tex":
            return (
                "\n\\begin{figure}[ht]\n\\centering\n"
                f"\\includegraphics[width=0.95\\linewidth]{{{rel}}}\n"
                f"\\caption{{{cap} \\emph{{{esc_tex(src)}}}}}\n\\label{{fig:{fid}}}\n\\end{{figure}}\n"
            )
        md = f"\n![Figure {n}]({rel})\n\n**Figure {n}.** {cap} *{src}*\n"
        return self._token(md)

    def table(self, tid: str) -> str:
        t = self.spec["tables"][tid]
        n = self._num("tab:" + tid)
        rows: list[list[str]] = []
        for row in t["rows"]:
            variants = [None]
            if "foreach" in row:
                variants = row["foreach"]
            for v in variants:
                rows.append([self._plain(c, f"table {tid}", v) for c in row["cells"]])
        head = [self._out(c) if self.mode == "tex" else c for c in t["columns"]]
        cap = self._plain(t["caption"], f"table {tid} caption")
        note = self._plain(t["note"], f"table {tid} note") if t.get("note") else ""
        if self.mode == "tex":
            align = t.get("align", "l" + "r" * (len(head) - 1))
            body = " \\\\\n".join(" & ".join(r) for r in rows)
            return (
                "\n\\begin{table}[ht]\n\\centering\\small\n"
                f"\\caption{{{cap}}}\\label{{tab:{tid}}}\n\\begin{{tabular}}{{{align}}}\n\\toprule\n"
                f"{' & '.join(head)} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
                + (f"\\par\\smallskip{{\\footnotesize {note}}}\n" if note else "")
                + "\\end{table}\n"
            )
        md = f"\n**Table {n}.** {cap}\n\n| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n"
        md += "".join("| " + " | ".join(c.replace("|", "/") for c in r) + " |\n" for r in rows)
        if note:
            md += f"\n*{note}*\n"
        return self._token(md)

    def references(self) -> str:
        refs = self.spec.get("references", [])
        if self.mode == "tex":
            items = "".join(
                f"\\item[{esc_tex(r['key'])}] {esc_tex(r['text'])}"
                + ("" if r.get("verified") else f" \\textbf{{[{UNVERIFIED}]}}")
                + "\n"
                for r in refs
            )
            return f"\n\\begin{{itemize}}\n{items}\\end{{itemize}}\n"
        md = "\n" + "".join(
            f"- **{r['key']}**: {r['text']}" + ("" if r.get("verified") else f" **[{UNVERIFIED}]**") + "\n"
            for r in refs
        )
        return self._token(md)

    def provenance(self) -> str:
        cols = ["record", "run id", "code version", "data", "seed"]
        rows = []
        for name in sorted(self.used):
            r = self.recs[name]
            cv = r["code_version"]
            seed = r["provenance"].get("seed")
            rows.append(
                [
                    name,
                    r["run_id"],
                    cv[:10] + ("+dirty" if cv.endswith("+dirty") else ""),
                    "synthetic" if r["provenance"].get("synthetic") else "real",
                    "-" if seed is None else str(seed),
                ]
            )
        if self.mode == "tex":
            body = " \\\\\n".join(" & ".join(esc_tex(c) for c in r) for r in rows)
            return (
                "\n\\begin{center}\\small\\begin{tabular}{lllll}\\toprule\n"
                + " & ".join(cols)
                + f" \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\\end{{tabular}}\\end{{center}}\n"
            )
        md = "\n| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
        md += "".join("| " + " | ".join(r) + " |\n" for r in rows)
        return self._token(md)

    # ---- driver
    def build(self, write: bool = True) -> dict[str, Any]:
        """Build the paper.  Returns {'tex','md','html','bound','records'}; raises BuildError on any problem."""
        tmpl = (self.template_dir / self.spec["template"]).read_text(encoding="utf-8")
        tree = parse_template(tmpl)
        self.load_records()
        self.validate_tree(tree, self.spec["template"])
        viol = self.lint_tree(tree, self.spec["template"])
        # spec-supplied prose
        for fid, f in self.spec.get("figures", {}).items():
            self.validate_tree(parse_template(f["caption"]), f"figure {fid} caption")
            viol += self.lint_tree(parse_template(f["caption"]), f"figure {fid} caption", plain=True)
        for tid, t in self.spec.get("tables", {}).items():
            for txt in [t["caption"], t.get("note", "")]:
                self.validate_tree(parse_template(txt), f"table {tid}")
            viol += self.lint_tree(parse_template(t["caption"]), f"table {tid} caption", plain=True)
            if t.get("note"):
                viol += self.lint_tree(parse_template(t["note"]), f"table {tid} note", plain=True)
            for row in t["rows"]:
                for sub in row.get("foreach", [None]):
                    for c in row["cells"]:
                        self.validate_tree(parse_template(_subst(c, sub)), f"table {tid} cell")
                        # labels are spec-declared identifiers: lint the cell skeleton with them blanked out
                        viol += self.lint_tree(
                            parse_template(re.sub(r"<<\w+>>", "X", c)), f"table {tid} cell", plain=True
                        )
                for v in row.get("foreach", []):
                    viol += lint_text(
                        v.get("label", ""),
                        f"table {tid} label",
                        self.p_allowed,
                        self.m_allowed,
                        self.w_allowed,
                        plain=True,
                    )
        for v in viol:
            self.errors.append(f"hand-typed number check: {v}")
        if not re.search(r"\\section\*?\{[^}]*[Ll]imit", tmpl):
            self.errors.append("template has no 'Limitations' section (required)")
        if self.errors:
            raise BuildError("\n".join(self.errors))

        # pass 0: dry run in md mode to assign figure/table numbers and the used-record set
        self.mode, self._tok = "md", {}
        self.render(tree, static_tex=True)
        self.bound = {}
        outputs: dict[str, str] = {}
        self.mode = "tex"
        body_tex = self.render(tree, static_tex=True)
        bound_tex = dict(self.bound)
        self.mode, self._tok = "md", {}
        body_md = tex_to_md(self.render(tree, static_tex=True))
        for k, v in self._tok.items():
            body_md = body_md.replace(k, v)
        declared = {n for n, c in self.spec["records"].items() if not c.get("optional")}
        unused = sorted(declared - self.used)
        if unused:
            raise BuildError(f"declared records never used in the prose: {unused}")
        title = re.search(r"\\title\{(.*?)\}", body_tex, re.S)
        outputs["tex"] = self._tex_doc(body_tex)
        outputs["md"] = body_md
        outputs["html"] = md_to_html(body_md, re.sub(r"\\[A-Za-z]+|[{}]", "", title.group(1)) if title else self.pid)
        audit = {
            "paper": self.pid,
            "bound_values": dict(sorted(bound_tex.items())),
            "records": {
                n: {
                    "run_id": self.recs[n]["run_id"],
                    "code_version": self.recs[n]["code_version"],
                    "synthetic": self.recs[n]["provenance"].get("synthetic"),
                }
                for n in sorted(self.used)
            },
            "optional_unavailable": dict(sorted(self.unavailable.items())),
            "lint": "passed",
        }
        outputs["audit"] = json.dumps(audit, indent=2, sort_keys=True) + "\n"
        if write:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            for ext, name in (("tex", f"{self.pid}.tex"), ("md", f"{self.pid}.md"), ("html", f"{self.pid}.html")):
                _write_if_changed(self.out_dir / name, outputs[ext])
            _write_if_changed(self.out_dir / "bound_values.json", outputs["audit"])
        return outputs

    def _tex_doc(self, body: str) -> str:
        pre = (
            "\\documentclass[11pt]{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}\n"
            "\\usepackage{amsmath,amssymb,booktabs,graphicx,xcolor}\n\\usepackage[margin=1in]{geometry}\n"
            "% GENERATED by axiom.paper.build from the template and records; do not edit by hand.\n"
            "\\begin{document}\n"
        )
        return pre + body.strip() + "\n\\end{document}\n"


def _scan_refs(s: str) -> list[str]:
    """Extract ``rec:...`` tokens from a condition: each runs to the next whitespace outside quotes/brackets."""
    out, i = [], 0
    while True:
        i = s.find("rec:", i)
        if i < 0:
            return out
        j, depth, quote = i, 0, False
        while j < len(s):
            ch = s[j]
            if ch == '"':
                quote = not quote
            elif not quote and ch == "[":
                depth += 1
            elif not quote and ch == "]":
                depth -= 1
            elif not quote and depth == 0 and ch.isspace():
                break
            j += 1
        out.append(s[i:j])
        i = j


def _subst(template: str, sub: dict | None) -> str:
    """Replace <<k>> / <<label>> in a spec cell with the row's declared key and label."""
    if not sub:
        return template
    return template.replace("<<k>>", sub["k"]).replace("<<label>>", sub.get("label", sub["k"]))


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def build_paper(spec_path: Path, **kw: Any) -> dict[str, str]:
    write = kw.pop("write", True)
    return PaperBuilder(spec_path, **kw).build(write=write)


def try_compile(tex_path: Path) -> str:
    """Optional: compile with a LaTeX engine if one exists.  Returns a status string; never required."""
    import shutil
    import subprocess

    for exe, args in (("tectonic", []), ("pdflatex", ["-interaction=nonstopmode", "-halt-on-error"])):
        if shutil.which(exe):
            r = subprocess.run([exe, *args, tex_path.name], cwd=tex_path.parent, capture_output=True, text=True)
            return f"{exe}: {'ok' if r.returncode == 0 else 'failed'}"
    return "no LaTeX engine found (tex source only)"


__all__ = ["BuildError", "PaperBuilder", "build_paper", "parse_template", "try_compile", "split_top"]
