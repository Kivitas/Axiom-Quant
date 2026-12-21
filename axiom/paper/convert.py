"""Tiny LaTeX-subset -> Markdown -> HTML converter (no LaTeX engine, no pandoc, no third-party packages).

Supports exactly the subset the paper templates use: sectioning, abstract, itemize/enumerate, textbf/emph/texttt,
inline and display math (kept verbatim for MathJax-capable viewers), a handful of escapes.  Anything else is left
as is, which is visible in the output rather than silently dropped.
"""

from __future__ import annotations

import html
import re

_ESC = {r"\%": "%", r"\&": "&", r"\_": "_", r"\#": "#", r"\$": "$", r"\{": "{", r"\}": "}"}


def _match_brace(s: str, i: int) -> int:
    """Index of the ``}`` matching the ``{`` at s[i]."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and (j == 0 or s[j - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced braces")


def _sub_cmd(s: str, cmd: str, fn) -> str:
    """Replace ``\\cmd{arg}`` (brace-matched, nestable) by fn(arg)."""
    pat = "\\" + cmd + "{"
    while True:
        i = s.find(pat)
        if i < 0:
            return s
        j = _match_brace(s, i + len(pat) - 1)
        s = s[:i] + fn(s[i + len(pat) : j]) + s[j + 1 :]


def _split_math(s: str) -> list[tuple[bool, str]]:
    """Split into (is_math, text) chunks on $...$ / $$...$$ (unescaped)."""
    parts, buf, i, n = [], [], 0, len(s)
    while i < n:
        if s[i] == "$" and (i == 0 or s[i - 1] != "\\"):
            delim = "$$" if s.startswith("$$", i) else "$"
            k = s.find(delim, i + len(delim))
            if k < 0:
                buf.append(s[i:])
                break
            parts.append((False, "".join(buf)))
            buf = []
            parts.append((True, s[i : k + len(delim)]))
            i = k + len(delim)
        else:
            buf.append(s[i])
            i += 1
    parts.append((False, "".join(buf)))
    return parts


def _text_to_md(t: str) -> str:
    t = _sub_cmd(t, "textbf", lambda a: f"**{a}**")
    t = _sub_cmd(t, "emph", lambda a: f"*{a}*")
    t = _sub_cmd(t, "textit", lambda a: f"*{a}*")
    t = _sub_cmd(t, "texttt", lambda a: f"`{a}`")
    t = _sub_cmd(t, "textsuperscript", lambda a: f"<sup>{a}</sup>")
    t = _sub_cmd(t, "textsc", lambda a: a)
    t = _sub_cmd(t, "text", lambda a: a)
    t = re.sub(r"\\(?:label|cite|ref)\{[^}]*\}", "", t)
    t = t.replace("---", "\u2014").replace("--", "\u2013").replace("~", "\u00a0").replace(r"\,", "\u202f")
    t = t.replace(r"\ ", " ").replace(r"\\", "\n")
    t = t.replace(r"\times", "\u00d7")
    for k, v in _ESC.items():
        t = t.replace(k, v)
    t = t.replace("``", "\u201c").replace("''", "\u201d")
    return t


def tex_to_md(src: str) -> str:
    """Convert body LaTeX (already number-bound) to Markdown."""
    src = re.sub(r"(?m)^[ \t]*%.*\n?", "", src)  # comment lines
    src = re.sub(r"(?<!\\)%.*", "", src)
    meta: dict[str, str] = {}
    for key in ("title", "author", "date"):
        m = re.search(r"\\" + key + r"\{", src)
        if m:
            j = _match_brace(src, m.end() - 1)
            meta[key] = src[m.end() : j]
            src = src[: m.start()] + src[j + 1 :]
    src = src.replace(r"\maketitle", "@@TITLE@@").replace(r"\documentclass", "")
    src = re.sub(r"\\begin\{abstract\}", "\n@@H2@@Abstract\n", src)
    src = re.sub(r"\\end\{abstract\}", "\n", src)
    src = re.sub(r"\\begin\{(itemize|enumerate)\}", "\n", src)
    src = re.sub(r"\\end\{(itemize|enumerate)\}", "\n", src)
    src = re.sub(r"\\item\s*", "\n- ", src)
    src = _sub_cmd(src, "section*", lambda a: f"\n@@H2@@{a}\n")
    src = _sub_cmd(src, "section", lambda a: f"\n@@H2@@{a}\n")
    src = _sub_cmd(src, "subsection", lambda a: f"\n@@H3@@{a}\n")
    src = _sub_cmd(src, "paragraph", lambda a: f"\n\n**{a}.** ")
    out = []
    for is_math, chunk in _split_math(src):
        out.append(chunk if is_math else _text_to_md(chunk))
    md = "".join(out)
    md = re.sub(
        r"\\(begin|end)\{(equation\*?|align\*?)\}", lambda m: "\n$$\n" if m.group(1) == "begin" else "\n$$\n", md
    )
    md = md.replace("@@H2@@", "## ").replace("@@H3@@", "### ")
    title = f"# {_text_to_md(meta.get('title', ''))}\n\n" if meta.get("title") else ""
    byline = ""
    if meta.get("author") or meta.get("date"):
        byline = f"*{_text_to_md(meta.get('author', ''))}{' | ' + meta['date'] if meta.get('date') else ''}*\n\n"
    md = md.replace("@@TITLE@@", title + byline)
    md = "\n".join(line.rstrip() for line in md.splitlines())
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md


def _render_img(m: re.Match) -> str:
    alt, src = m.group(1), m.group(2)
    raw_src = re.sub(r"[\s\x00-\x1f]+", "", html.unescape(src)).lower()
    sm = re.match(r"^([a-z][a-z0-9+.-]*):", raw_src)
    if sm and sm.group(1) not in ("http", "https"):
        return alt
    return f'<img alt="{alt}" src="{src}">'


def _inline(s: str) -> str:
    """Inline markdown -> HTML (code, bold, italic, sup, math kept verbatim)."""
    parts = _split_math(s)
    out = []
    for is_math, chunk in parts:
        if is_math:
            out.append(f'<span class="math">{html.escape(chunk)}</span>')
            continue
        chunk = html.escape(chunk, quote=True)
        chunk = chunk.replace("&lt;sup&gt;", "<sup>").replace("&lt;/sup&gt;", "</sup>")
        chunk = re.sub(r"`([^`]+)`", r"<code>\1</code>", chunk)
        chunk = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", chunk)
        chunk = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", chunk)
        chunk = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _render_img, chunk)
        out.append(chunk)
    return "".join(out)


def md_to_html(md: str, title: str = "") -> str:
    """Render the Markdown subset the builder emits (headings, paragraphs, lists, pipe tables, images)."""
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
        elif ln.startswith("$$"):
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].startswith("$$"):
                buf.append(lines[j])
                j += 1
            out.append(f'<div class="math">$$ {html.escape(" ".join(buf))} $$</div>')
            i = j + 1
        elif ln.startswith("#"):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{_inline(ln[n:].strip())}</h{n}>")
            i += 1
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
        elif ln.startswith("|"):
            start = i
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            if len(rows) < 2:
                out.append(f"<p>{_inline(' '.join(lines[start:i]))}</p>")
                continue
            head, body = rows[0], [r for r in rows[2:]]
            t = "<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            for r in body:
                t += "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>"
            out.append(t + "</tbody></table>")
        else:
            buf = [ln]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "- ", "|", "$$")):
                buf.append(lines[i])
                i += 1
            out.append(f"<p>{_inline(' '.join(buf))}</p>")
    css = (
        "body{font:16px/1.5 Georgia,serif;max-width:48rem;margin:2rem auto;padding:0 1rem;color:#222}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}td,th{border:1px solid #bbb;padding:.2rem .5rem}"
        "img{max-width:100%}code{background:#f3f3f3;padding:0 .2rem}.math{font-family:monospace}"
    )
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{css}</style>'
        f"</head><body>{''.join(out)}</body></html>\n"
    )
