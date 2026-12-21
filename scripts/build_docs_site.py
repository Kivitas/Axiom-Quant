"""Build the static AXIOM documentation site into ``docs/site/``.

Everything on the site is generated from existing repository files (README.md, LIMITATIONS.md,
docs/RESULTS.md, docs/APP_DATA_POLICY.md, papers/out/*/*.html, docs/figures/*.png). No numbers or
results are typed here. The output is plain HTML and CSS that works from ``file://``; the only
script is a tiny inline filter on the search page, and every page is fully readable without it.

Markdown is converted by a small, safe converter (all source text is HTML-escaped; raw HTML in a
source is shown as text, never interpreted). Paper HTML is re-serialised through a tag/attribute
allow-list. The build is deterministic: it contains no timestamps, so two runs are byte-identical.

Usage: ``python scripts/build_docs_site.py [--out docs/site]``
"""

from __future__ import annotations

import argparse
import hashlib
import html
import pathlib
import re
import shutil
import struct
from html.parser import HTMLParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
MOCK_CAPTION = "mock contract fixture, not market data"
BRAND = "AXIOM by kivitas"

# ---------------------------------------------------------------------------------------------
# Markdown converter
# ---------------------------------------------------------------------------------------------


def slugify(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text)
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s or "section"


def png_size(path: pathlib.Path) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return int(w), int(h)
    except OSError:
        return None


class Md:
    """Small Markdown subset: headings, paragraphs, lists, tables, fences, quotes, images, links."""

    def __init__(self, root: str, page_links: dict[str, str], used_figs: set[str], shift: int = 0,
                 li_ids: bool = False):
        self.li_ids = li_ids
        self.root = root  # relative prefix from the page to the site root ("" or "../")
        self.page_links = page_links  # source path -> site path (relative to site root)
        self.used_figs = used_figs
        self.shift = shift
        self.ids: dict[str, int] = {}

    # -- inline ---------------------------------------------------------------------------
    def inline(self, text: str) -> str:
        stash: list[str] = []

        def keep(s: str) -> str:
            stash.append(s)
            return f"\x00{len(stash) - 1}\x00"

        text = re.sub(r"`([^`]+)`", lambda m: keep("<code>" + html.escape(m.group(1)) + "</code>"), text)
        text = html.escape(text, quote=False)

        def img(m: re.Match[str]) -> str:
            alt, src = html.unescape(m.group(1)), html.unescape(m.group(2))
            return keep(self.image_tag(alt, src))

        text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", img, text)

        def link(m: re.Match[str]) -> str:
            label, href = m.group(1), html.unescape(m.group(2))
            target = self.resolve_link(href)
            if target is None:
                return keep(f"<span class=\"nolink\">{label}</span>")
            return keep(f"<a href=\"{html.escape(target)}\">{label}</a>")

        text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<![\*\w])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\*\w])", r"<em>\1</em>", text)
        return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)

    def resolve_link(self, href: str) -> str | None:
        if re.match(r"^[a-z][a-z0-9+.-]*:", href, re.I) or href.startswith("//"):
            return None  # external links are rendered as plain text
        if href.startswith("#"):
            return href
        path, _, frag = href.partition("#")
        path = path.lstrip("./")
        if path in self.page_links:
            return self.root + self.page_links[path] + (("#" + frag) if frag else "")
        return None

    def image_tag(self, alt: str, src: str) -> str:
        name = pathlib.PurePosixPath(src).name
        if re.match(r"^[a-z][a-z0-9+.-]*:", src, re.I) or not (FIG_DIR / name).is_file():
            return f"<em class=\"nolink\">[figure not available: {html.escape(alt or name)}]</em>"
        self.used_figs.add(name)
        alt = alt.strip() or name.rsplit(".", 1)[0].replace("_", " ")
        size = png_size(FIG_DIR / name)
        dims = f" width=\"{size[0]}\" height=\"{size[1]}\"" if size else ""
        return (f"<img src=\"{self.root}figures/{html.escape(name)}\" alt=\"{html.escape(alt)}\"{dims} "
                "loading=\"lazy\" decoding=\"async\">")

    # -- blocks ---------------------------------------------------------------------------
    def heading_id(self, text: str) -> str:
        base = slugify(text)
        n = self.ids.get(base, 0)
        self.ids[base] = n + 1
        return base if n == 0 else f"{base}-{n}"

    def convert(self, md: str) -> str:
        return self.blocks(md.replace("\r\n", "\n").split("\n"))

    @staticmethod
    def _is_table_start(lines: list[str], i: int) -> bool:
        return (lines[i].lstrip().startswith("|") and i + 1 < len(lines)
                and re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", lines[i + 1]) is not None)

    @staticmethod
    def _list_marker(line: str) -> re.Match[str] | None:
        return re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)

    def _starts_block(self, lines: list[str], i: int) -> bool:
        ln = lines[i]
        return bool(ln.startswith("```") or re.match(r"^#{1,6}\s", ln) or ln.startswith(">")
                    or self._list_marker(ln) or self._is_table_start(lines, i)
                    or re.match(r"^(-{3,}|\*{3,})\s*$", ln))

    def blocks(self, lines: list[str]) -> str:
        out: list[str] = []
        i, n = 0, len(lines)
        while i < n:
            ln = lines[i]
            if not ln.strip():
                i += 1
            elif ln.startswith("```"):
                i += 1
                code: list[str] = []
                while i < n and not lines[i].startswith("```"):
                    code.append(lines[i])
                    i += 1
                i += 1
                out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            elif (m := re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", ln)):
                level = min(6, len(m.group(1)) + self.shift)
                out.append(f"<h{level} id=\"{self.heading_id(m.group(2))}\">{self.inline(m.group(2))}</h{level}>")
                i += 1
            elif re.match(r"^(-{3,}|\*{3,})\s*$", ln):
                out.append("<hr>")
                i += 1
            elif self._is_table_start(lines, i):
                j = i + 2
                while j < n and lines[j].lstrip().startswith("|"):
                    j += 1
                out.append(self.table(lines[i:j]))
                i = j
            elif ln.startswith(">"):
                j = i
                quote: list[str] = []
                while j < n and lines[j].startswith(">"):
                    quote.append(re.sub(r"^>\s?", "", lines[j]))
                    j += 1
                out.append("<blockquote>" + self.blocks(quote) + "</blockquote>")
                i = j
            elif self._list_marker(ln):
                i = self.list_block(lines, i, out)
            else:
                j = i
                para: list[str] = []
                while j < n and lines[j].strip() and (j == i or not self._starts_block(lines, j)):
                    para.append(lines[j].strip())
                    j += 1
                text = " ".join(para)
                if re.fullmatch(r"!\[[^\]]*\]\([^)\s]+\)", text):
                    m2 = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", text)
                    assert m2
                    tag = self.image_tag(m2.group(1), m2.group(2))
                    cap = html.escape(m2.group(1))
                    out.append(f"<figure>{tag}<figcaption>{cap}</figcaption></figure>" if cap and tag.startswith("<img")
                               else f"<p>{tag}</p>")
                else:
                    out.append(f"<p>{self.inline(text)}</p>")
                i = j
        return "\n".join(out)

    def list_block(self, lines: list[str], i: int, out: list[str]) -> int:
        n = len(lines)
        first = self._list_marker(lines[i])
        assert first
        base = len(first.group(1).expandtabs(4))
        ordered = first.group(2)[0].isdigit()
        items: list[list[str]] = []
        while i < n:
            m = self._list_marker(lines[i])
            if m and len(m.group(1).expandtabs(4)) == base and m.group(2)[0].isdigit() == ordered:
                items.append([m.group(3)])
                i += 1
                continue
            if not items:
                break
            ln = lines[i]
            if not ln.strip():
                k = i
                while k < n and not lines[k].strip():
                    k += 1
                if k < n and (self._list_marker(lines[k]) or lines[k].startswith("  ")):
                    nm = self._list_marker(lines[k])
                    indent = len(lines[k]) - len(lines[k].lstrip())
                    if (nm and indent == base and nm.group(2)[0].isdigit() != ordered) or (not nm and indent <= base):
                        break
                    items[-1].append("")
                    i += 1
                    continue
                break
            indent = len(ln) - len(ln.lstrip())
            if indent > base:
                items[-1].append(ln[min(len(ln) - len(ln.lstrip()), base + 2):])
                i += 1
            elif m or self._starts_block(lines, i):
                break
            else:
                items[-1].append(ln.strip())  # lazy continuation
                i += 1
        tag = "ol" if ordered else "ul"
        start = ""
        if ordered:
            num = int(first.group(2)[:-1])
            if num != 1:
                start = f" start=\"{num}\""
        lis = []
        for idx, it in enumerate(items):
            body = self.blocks(it)
            if body.startswith("<p>") and body.count("<p>") == 1 and body.endswith("</p>"):
                body = body[3:-4]
            lid = f" id=\"item-{int(first.group(2)[:-1]) + idx}\"" if (self.li_ids and ordered) else ""
            lis.append(f"<li{lid}>{body}</li>")
        out.append(f"<{tag}{start}>" + "".join(lis) + f"</{tag}>")
        return i

    def table(self, rows: list[str]) -> str:
        def cells(r: str) -> list[str]:
            r = r.strip()
            r = r[1:] if r.startswith("|") else r
            r = r[:-1] if r.endswith("|") and not r.endswith("\\|") else r
            return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r)]

        head = cells(rows[0])
        body = [cells(r) for r in rows[2:]]
        th = "".join(f"<th scope=\"col\">{self.inline(c)}</th>" for c in head)
        trs = "".join("<tr>" + "".join(f"<td>{self.inline(c)}</td>" for c in r) + "</tr>" for r in body)
        return f"<div class=\"tablewrap\"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"


def split_sections(md: str, level: int = 2) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown at headings of the given level (code fences respected)."""
    prefix = "#" * level + " "
    intro: list[str] = []
    secs: list[tuple[str, list[str]]] = []
    fence = False
    for ln in md.replace("\r\n", "\n").split("\n"):
        if ln.startswith("```"):
            fence = not fence
        if not fence and ln.startswith(prefix):
            secs.append((ln[len(prefix):].strip(), []))
        elif secs:
            secs[-1][1].append(ln)
        else:
            intro.append(ln)
    return "\n".join(intro), [(t, "\n".join(b)) for t, b in secs]


# ---------------------------------------------------------------------------------------------
# Paper HTML sanitiser (allow-list re-serialisation)
# ---------------------------------------------------------------------------------------------

_ALLOWED = {"h2", "h3", "h4", "p", "em", "strong", "table", "thead", "tbody", "tr", "td", "th", "ul", "ol", "li",
            "code", "pre", "br", "span", "sub", "sup", "blockquote", "img", "div"}
_VOID = {"br", "img"}


class _Clean(HTMLParser):
    def __init__(self, root: str, used_figs: set[str]):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.root = root
        self.used = used_figs
        self.skip = 0
        self.in_h = False
        self.h_buf: list[str] = []
        self.h_tag = ""
        self.ids: dict[str, int] = {}
        self.h1_seen = False
        self.in_body = False
        self.in_table = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "body":
            self.in_body = True
            return
        if not self.in_body:
            return
        if tag == "h1":
            self.skip += 1
            self.h1_seen = True
            return
        if tag in ("script", "style", "iframe", "object", "embed"):
            self.skip += 1
            return
        if self.skip or tag not in _ALLOWED:
            return
        if tag == "table":
            self.out.append("<div class=\"tablewrap\">")
            self.in_table += 1
        if tag == "img":
            name = pathlib.PurePosixPath(a.get("src", "")).name
            if (FIG_DIR / name).is_file():
                self.used.add(name)
                size = png_size(FIG_DIR / name)
                dims = f" width=\"{size[0]}\" height=\"{size[1]}\"" if size else ""
                alt = html.escape(a.get("alt", "") or name)
                self.out.append(f"<img src=\"{self.root}figures/{html.escape(name)}\" alt=\"{alt}\"{dims} "
                                "loading=\"lazy\" decoding=\"async\">")
            else:
                self.out.append(f"<em class=\"nolink\">[figure not available: {html.escape(a.get('alt', ''))}]</em>")
            return
        extra = ""
        if tag in ("td", "th") and a.get("colspan", "").isdigit():
            extra = f" colspan=\"{a['colspan']}\""
        if tag == "th":
            extra += " scope=\"col\""
        if tag == "span" and a.get("class") == "math":
            extra = " class=\"math\""
        if tag in ("h2", "h3", "h4"):
            self.in_h, self.h_tag, self.h_buf = True, tag, []
            self.out.append(f"@@H:{tag}@@")
            return
        self.out.append(f"<{tag}{extra}>")

    def handle_endtag(self, tag: str) -> None:
        if tag == "body":
            self.in_body = False
            return
        if not self.in_body:
            return
        if tag == "h1" or tag in ("script", "style", "iframe", "object", "embed"):
            self.skip = max(0, self.skip - 1)
            return
        if self.skip or tag not in _ALLOWED or tag in _VOID:
            return
        if tag in ("h2", "h3", "h4") and self.in_h:
            text = "".join(self.h_buf)
            base = slugify(text)
            n = self.ids.get(base, 0)
            self.ids[base] = n + 1
            hid = base if n == 0 else f"{base}-{n}"
            for k in range(len(self.out) - 1, -1, -1):
                if self.out[k] == f"@@H:{tag}@@":
                    self.out[k] = f"<{tag} id=\"{hid}\">"
                    break
            self.out.append(f"</{tag}>")
            self.in_h = False
            return
        self.out.append(f"</{tag}>")
        if tag == "table":
            self.out.append("</div>")

    def handle_data(self, data: str) -> None:
        if not self.in_body or self.skip:
            return
        if self.in_h:
            self.h_buf.append(data)
        self.out.append(html.escape(data, quote=False))


def clean_paper_html(src: str, root: str, used_figs: set[str]) -> str:
    p = _Clean(root, used_figs)
    p.feed(src)
    body = "".join(p.out)

    def alt_fix(m: re.Match[str]) -> str:
        cap = re.sub(r"<[^>]+>", "", m.group(4))
        cap = re.sub(r"\s+", " ", cap).strip()
        cap = (cap[:200].rsplit(" ", 1)[0] + "...") if len(cap) > 200 else cap
        return m.group(1) + f"alt=\"{html.escape(m.group(2) + '. ' + cap)}\"" + m.group(3)

    body = re.sub(r"(<img src=\"[^\"]*\" )alt=\"(Figure \d+)\"( [^>]*>\s*</p>\s*<p><strong>\2\.</strong>)(.*?)(?=<em>Source|</p>)",
                  alt_fix, body, flags=re.S)
    return body


# ---------------------------------------------------------------------------------------------
# Site assembly
# ---------------------------------------------------------------------------------------------

CSS = """\
:root{--bg:#fbfbfa;--fg:#1d2024;--muted:#5a626b;--line:#d9dcdf;--card:#ffffff;--accent:#0b5cad;--accent-fg:#fff;
--code:#f0f1f2;--warn-bg:#fff6dc;--warn-line:#c99a00;color-scheme:light dark}
@media (prefers-color-scheme:dark){:root{--bg:#14171a;--fg:#e6e8ea;--muted:#9aa3ab;--line:#2c3238;--card:#1b1f23;
--accent:#6cb2ff;--accent-fg:#06121f;--code:#23282d;--warn-bg:#2b2410;--warn-line:#b38a00}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
a{color:var(--accent)}
a:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.skip{position:absolute;left:-999px;top:0;background:var(--accent);color:var(--accent-fg);padding:.5rem 1rem;z-index:10}
.skip:focus{left:0}
header.site{border-bottom:1px solid var(--line);background:var(--card)}
.bar{max-width:62rem;margin:0 auto;padding:.75rem 16px}
.brand{font-weight:700;font-size:1.15rem;color:var(--fg);text-decoration:none}
nav ul{list-style:none;margin:.5rem 0 0;padding:0;display:flex;flex-wrap:wrap;gap:.25rem .5rem}
nav a{display:inline-block;padding:.3rem .6rem;border-radius:6px;text-decoration:none;color:var(--fg);border:1px solid transparent}
nav a:hover{border-color:var(--line)}
nav a[aria-current=page]{background:var(--accent);color:var(--accent-fg)}
main{max-width:62rem;margin:0 auto;padding:1rem 16px 3rem;overflow-wrap:break-word}
footer.site{border-top:1px solid var(--line);color:var(--muted);font-size:.9rem}
h1{font-size:1.8rem;line-height:1.25}h2{margin-top:2rem;font-size:1.4rem}h3{margin-top:1.5rem;font-size:1.15rem}
h2,h3,h4{line-height:1.3}
code{background:var(--code);padding:.05rem .3rem;border-radius:4px;font-size:.9em;overflow-wrap:anywhere}
pre{background:var(--code);padding:.75rem 1rem;border-radius:6px;overflow-x:auto}
pre code{padding:0;background:none;overflow-wrap:normal}
img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px;background:#fff}
figure{margin:1.25rem 0}figcaption{color:var(--muted);font-size:.9rem;margin-top:.35rem}
.tablewrap{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;font-size:.92rem}
th,td{border:1px solid var(--line);padding:.3rem .6rem;text-align:left;vertical-align:top}
thead th{background:var(--code)}
blockquote{margin:1rem 0;padding:.25rem 1rem;border-left:4px solid var(--accent);background:var(--card)}
.note{background:var(--warn-bg);border-left:4px solid var(--warn-line);padding:.5rem 1rem;margin:1rem 0}
.nolink{color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:1rem;padding:0;list-style:none}
.cards li{border:1px solid var(--line);background:var(--card);border-radius:8px;padding:.75rem 1rem}
.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,18rem),1fr));gap:1rem}
.pager{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;margin-top:2rem}
details{margin:1rem 0}summary{cursor:pointer;font-weight:600}
input[type=search]{width:100%;max-width:30rem;padding:.5rem;font:inherit;border:1px solid var(--line);
border-radius:6px;background:var(--card);color:var(--fg)}
.hits li{margin:.4rem 0}.hits small{display:block;color:var(--muted)}
@media (max-width:480px){body{font-size:15.5px}h1{font-size:1.5rem}}
"""

NAV = [("index.html", "Home"), ("results/index.html", "Results"), ("papers/index.html", "Papers"),
       ("limitations.html", "Limitations"), ("data-policy.html", "Data policy"), ("app.html", "App guide"),
       ("reproduce.html", "Reproduce"), ("search.html", "Search")]

SEARCH_JS = """\
(function(){var q=document.getElementById('q');if(!q)return;var items=[].slice.call(document.querySelectorAll('[data-h]'));
var c=document.getElementById('count');
q.addEventListener('input',function(){var t=q.value.toLowerCase().split(/\\s+/).filter(Boolean),n=0;
items.forEach(function(li){var h=li.getAttribute('data-h'),ok=t.every(function(w){return h.indexOf(w)>-1});
li.hidden=!ok;if(ok)n++});c.textContent=t.length?n+' matching entries':''});})();"""


class Site:
    def __init__(self, out: pathlib.Path):
        self.out = out
        self.used_figs: set[str] = set()
        self.index: list[tuple[str, str, str, str]] = []  # (page title, heading, url, snippet)
        self.sources: list[tuple[str, str]] = []

    def read(self, rel: str) -> str:
        p = ROOT / rel
        data = p.read_bytes()
        self.sources.append((rel, hashlib.sha256(data).hexdigest()[:12]))
        return data.decode("utf-8")

    def write(self, rel: str, content: str) -> None:
        p = self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")

    def page(self, rel: str, title: str, body: str, nav_key: str, desc: str = "") -> None:
        depth = rel.count("/")
        root = "../" * depth
        cur = " aria-current=\"page\""
        items = "".join(
            f"<li><a href=\"{root}{href}\"{cur if href == nav_key else ''}>{label}</a></li>"
            for href, label in NAV)
        doc = (
            "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<meta name=\"color-scheme\" content=\"light dark\">\n"
            f"<title>{html.escape(title)} | AXIOM</title>\n"
            + (f"<meta name=\"description\" content=\"{html.escape(desc)}\">\n" if desc else "")
            + f"<link rel=\"stylesheet\" href=\"{root}style.css\">\n</head>\n<body>\n"
            "<a class=\"skip\" href=\"#main\">Skip to content</a>\n"
            f"<header class=\"site\"><div class=\"bar\"><a class=\"brand\" href=\"{root}index.html\">{BRAND}</a>\n"
            f"<nav aria-label=\"Main\"><ul>{items}</ul></nav></div></header>\n"
            f"<main id=\"main\">\n{body}\n</main>\n"
            f"<footer class=\"site\"><div class=\"bar\">{BRAND}. Static site generated from repository files; "
            "no live data, no scripts needed to read it.</div></footer>\n</body>\n</html>\n")
        self.write(rel, doc)
        self.add_index(title, rel, body)

    def add_index(self, title: str, url: str, body: str) -> None:
        parts = re.split(r"(<h[1-3] id=\"[^\"]*\">.*?</h[1-3]>)", body, flags=re.S)
        self.index.append((title, title, url, self._snip(parts[0])))
        for k in range(1, len(parts), 2):
            m = re.match(r"<h[1-3] id=\"([^\"]*)\">(.*?)</h[1-3]>", parts[k], re.S)
            if not m:
                continue
            head = html.unescape(re.sub(r"<[^>]+>", "", m.group(2)))
            nxt = parts[k + 1] if k + 1 < len(parts) else ""
            self.index.append((title, head, f"{url}#{m.group(1)}", self._snip(nxt)))

    @staticmethod
    def _snip(frag: str) -> str:
        frag = re.sub(r"<(pre|table|figure)\b.*?</\1>", " ", frag, flags=re.S)
        t = html.unescape(re.sub(r"<[^>]+>", " ", frag))
        t = re.sub(r"\s+", " ", t).strip()
        return t[:240]

    # -- pages ----------------------------------------------------------------------------
    def build(self) -> None:
        if self.out.exists():
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True)
        readme = self.read("README.md")
        limits = self.read("LIMITATIONS.md")
        results = self.read("docs/RESULTS.md")
        policy = self.read("docs/APP_DATA_POLICY.md")

        res_intro, res_secs = split_sections(results)
        res_files = [f"results/{i + 1:02d}-{re.sub(r'^[0-9]+-', '', slugify(t))[:48].rstrip('-')}.html" for i, (t, _) in enumerate(res_secs)]
        page_links = {"LIMITATIONS.md": "limitations.html", "docs/RESULTS.md": "results/index.html",
                      "RESULTS.md": "results/index.html", "docs/APP_DATA_POLICY.md": "data-policy.html",
                      "APP_DATA_POLICY.md": "data-policy.html", "README.md": "index.html"}

        def md(root: str, shift: int = 0) -> Md:
            return Md(root, page_links, self.used_figs, shift)

        self.build_home(readme, limits, md(""))
        self.build_results(res_intro, res_secs, res_files, md)
        self.build_papers(md)
        title_l = re.match(r"#\s+(.*)", limits)
        self.page("limitations.html", title_l.group(1) if title_l else "Limitations",
                  Md("", page_links, self.used_figs, 0, li_ids=True).convert(limits), "limitations.html", "Full LIMITATIONS.md of the repository.")
        self.page("data-policy.html", "Data policy", md("").convert(policy), "data-policy.html",
                  "App data policy, rendered from docs/APP_DATA_POLICY.md.")
        self.build_app(readme, md(""))
        self.build_reproduce(readme, res_intro, md(""))
        self.build_search()
        self.write("style.css", CSS)
        (self.out / "figures").mkdir(exist_ok=True)
        for name in sorted(self.used_figs):
            shutil.copyfile(FIG_DIR / name, self.out / "figures" / name)

    def build_home(self, readme: str, limits: str, m: Md) -> None:
        intro, secs = split_sections(readme)
        by = {t: b for t, b in secs}
        parts = [m.convert(intro)]
        for key, label in (("What is implemented", "What is implemented"),):
            for t, b in secs:
                if t.startswith(key):
                    parts.append(f"<details><summary>{html.escape(label)} (full table from the README)</summary>"
                                 + Md("", m.page_links, self.used_figs, 0).convert(b.split("**Results**")[0]) + "</details>")
        for t, b in secs:
            if t.startswith("Not implemented"):
                parts.append(f"<h2 id=\"not-implemented\">{html.escape(t)}</h2>" + m.convert(b))
        # honest negative-results summary: README table cells' bold statements + LIMITATIONS headings
        neg: list[str] = []
        for t, b in secs:
            if t.startswith("What is implemented"):
                for row in b.split("\n"):
                    cells = [c.strip() for c in row.strip().strip("|").split("|")]
                    if len(cells) >= 3 and not set(cells[0]) <= set("-: "):
                        bolds = re.findall(r"\*\*(.+?)\*\*", cells[2])
                        if bolds:
                            neg.append(f"<li><strong>{m.inline(cells[0])}.</strong> "
                                       + "; ".join(m.inline(x) for x in bolds) + "</li>")
        heads = "".join(
            f"<li><a href=\"limitations.html#item-{num}\">{m.inline(lead)}</a></li>"
            for num, lead in re.findall(r"^(\d+)\.\s+\*\*(.+?)\*\*", limits, re.M))
        parts.append("<h2 id=\"negative-results\">Negative results and limits, up front</h2>"
                     "<p>Quoted from the README table (bold statements) and the bold titles of the numbered items in LIMITATIONS.md. "
                     "Read <a href=\"limitations.html\">the full Limitations page</a> before citing anything.</p>"
                     f"<ul>{''.join(neg)}</ul><h3 id=\"limitations-headings\">Numbered limitations (titles from LIMITATIONS.md)</h3>"
                     f"<ul>{heads}</ul>")
        for t, b in secs:
            if t.startswith("Design rules"):
                parts.append(f"<h2 id=\"design-rules\">{html.escape(t)}</h2>" + m.convert(b))
        cards = ("<ul class=\"cards\"><li><a href=\"results/index.html\">Results</a><br>Figures and tables by section.</li>"
                 "<li><a href=\"papers/index.html\">Papers</a><br>Three number-bound papers.</li>"
                 "<li><a href=\"app.html\">App guide</a><br>Run the dashboard.</li>"
                 "<li><a href=\"reproduce.html\">Reproduce</a><br>Commands and provenance.</li></ul>")
        parts.insert(1, cards)
        del by
        self.page("index.html", "AXIOM", "\n".join(parts), "index.html",
                  "AXIOM: a reproducible quantitative research platform (documentation).")

    def build_results(self, intro: str, secs: list[tuple[str, str]], files: list[str], md) -> None:
        m0 = md("results/".count("/") * "../")
        toc = "".join(f"<li><a href=\"{pathlib.PurePosixPath(f).name}\">{m0.inline(t)}</a></li>"
                      for (t, _), f in zip(secs, files, strict=True))
        body = ("<h1 id=\"results\">Results</h1>" + m0.convert(intro.replace("# AXIOM results", "")) +
                f"<h2 id=\"sections\">Sections ({len(secs)})</h2><ol class=\"toc\">{toc}</ol>")
        self.page("results/index.html", "Results", body, "results/index.html",
                  "Sections of docs/RESULTS.md with their figures.")
        for k, ((t, b), f) in enumerate(zip(secs, files, strict=True)):
            m = md("../", shift=-1)
            inner = m.convert(f"## {t}\n{b}")
            prev_l = (f"<a href=\"{pathlib.PurePosixPath(files[k - 1]).name}\">&larr; {m.inline(secs[k - 1][0])}</a>"
                      if k else "<span></span>")
            next_l = (f"<a href=\"{pathlib.PurePosixPath(files[k + 1]).name}\">{m.inline(secs[k + 1][0])} &rarr;</a>"
                      if k + 1 < len(files) else "<span></span>")
            body = (f"<p><a href=\"index.html\">All result sections</a></p>{inner}"
                    f"<nav class=\"pager\" aria-label=\"Sections\">{prev_l}{next_l}</nav>")
            self.page(f, re.sub(r"<[^>]+>", "", html.unescape(m.inline(t)))[:90], body, "results/index.html")

    def build_papers(self, md) -> None:
        paper_dirs = sorted((ROOT / "papers" / "out").glob("paper*"))
        cards = []
        for d in paper_dirs:
            src = sorted(d.glob("*.html"))
            if not src:
                continue
            rel = src[0].relative_to(ROOT).as_posix()
            raw = self.read(rel)
            tm = re.search(r"<title>(.*?)</title>", raw, re.S)
            title = html.unescape(tm.group(1)).strip() if tm else d.name
            body = clean_paper_html(raw, "../", self.used_figs)
            fname = f"papers/{d.name}.html"
            note = ("<div class=\"note\"><strong>Note:</strong> LaTeX was not compiled (no LaTeX engine was available). "
                    "This page is the paper builder's own HTML rendering; every number in it is bound to a recorded run.</div>")
            self.page(fname, title[:90], f"<p><a href=\"index.html\">All papers</a></p><h1 id=\"paper\">{html.escape(title)}</h1>"
                      f"{note}{body}", "papers/index.html")
            cards.append(f"<li><a href=\"{d.name}.html\">{html.escape(title)}</a><br><small>{html.escape(rel)}</small></li>")
        body = ("<h1 id=\"papers\">Papers</h1><div class=\"note\"><strong>LaTeX was not compiled.</strong> "
                "These are the HTML renderings written by the paper builder from recorded runs; the PDF/LaTeX path is untested.</div>"
                f"<ul class=\"cards\">{''.join(cards)}</ul>")
        self.page("papers/index.html", "Papers", body, "papers/index.html", "Number-bound papers.")

    def build_app(self, readme: str, m: Md) -> None:
        _, secs = split_sections(readme)
        guide = "".join(m.convert(f"## {t}\n{b}") for t, b in secs if t.startswith("Running the dashboard"))
        shots = sorted(p.name for p in FIG_DIR.glob("app_*.png"))
        figs = []
        for name in shots:
            mm_mock = re.match(r"app_(.*?)_mock_fixture_(\d+)\.png$", name)
            mm_real = re.match(r"app_v3_realserver_testfile_(.*?)_(\d+)\.png$", name)
            mm_cur = re.match(r"app_current_(.*?)_(\d+_.*)\.png$", name)
            if mm_mock:
                label = mm_mock.group(1).replace("_", " ")
                width = mm_mock.group(2)
                caption = f"{label.capitalize()}, {width} px wide: {MOCK_CAPTION}"
                alt = f"Dashboard screenshot, {label}, {width} px wide ({MOCK_CAPTION})"
            elif mm_real:
                label = mm_real.group(1).replace("_", " ")
                width = mm_real.group(2)
                note = "real FastAPI server with uploaded seeded RNG test CSV (not market data)"
                caption = f"{label.capitalize()}, {width} px wide: {note}"
                alt = f"Dashboard screenshot, {label}, {width} px wide ({note})"
            elif mm_cur:
                label = (mm_cur.group(1) + " " + mm_cur.group(2)).replace("_", " ")
                note = "real FastAPI server with uploaded seeded RNG test CSV (not market data)"
                caption = f"{label.capitalize()}: {note}"
                alt = f"Dashboard screenshot, {label} ({note})"
            else:
                label = name.removeprefix("app_").removesuffix(".png").replace("_", " ")
                note = "seeded test data (not market data)"
                caption = f"{label.capitalize()}: {note}"
                alt = f"Dashboard screenshot, {label} ({note})"
            self.used_figs.add(name)
            size = png_size(FIG_DIR / name)
            dims = f" width=\"{size[0]}\" height=\"{size[1]}\"" if size else ""
            figs.append(f"<figure><img src=\"figures/{name}\" alt=\"{html.escape(alt)}\"{dims} loading=\"lazy\" "
                        f"decoding=\"async\"><figcaption>{html.escape(caption)}</figcaption></figure>")
        body = ("<h1 id=\"app-guide\">App guide</h1>" + guide +
                "<p>The app shows only data from your own provider key or your own uploaded files; read the "
                "<a href=\"data-policy.html\">data policy</a>.</p>"
                "<h2 id=\"screenshots\">Screenshots</h2>"
                "<div class=\"note\">None of the screenshots below show real market data. Mock-fixture shots were taken "
                "against a contract test server; real-server shots use uploaded files of seeded random numbers.</div>"
                f"<div class=\"shots\">{''.join(figs)}</div>")
        self.page("app.html", "App guide", body, "app.html", "How to run the dashboard.")

    def build_reproduce(self, readme: str, res_intro: str, m: Md) -> None:
        _, secs = split_sections(readme)
        parts = ["<h1 id=\"reproduce\">Provenance and how to reproduce</h1>"]
        for t, b in secs:
            if t.startswith("Quickstart"):
                parts.append(m.convert(f"## {t}\n{b}"))
        parts.append("<h2 id=\"provenance\">Provenance</h2>")
        for t, b in secs:
            if t.startswith("What is implemented"):
                for row in b.split("\n"):
                    cells = [c.strip() for c in row.strip().strip("|").split("|")]
                    if cells and cells[0] == "Provenance" and len(cells) >= 3:
                        parts.append(f"<p>{m.inline(cells[1])} <em>{m.inline(cells[2])}</em></p>")
        parts.append(m.convert(res_intro.replace("# AXIOM results", "")))
        for t, b in secs:
            if t.startswith("Design rules") or t.startswith("Layout"):
                parts.append(m.convert(f"## {t}\n{b}"))
        rows = "".join(f"<tr><td><code>{html.escape(p)}</code></td><td><code>{h}</code></td></tr>"
                       for p, h in sorted(set(self.sources)))
        parts.append("<h2 id=\"sources\">Source files of this site</h2><p>SHA-256 prefixes of the files this site "
                     "was generated from, at build time.</p><div class=\"tablewrap\"><table><thead><tr><th scope=\"col\">file</th>"
                     f"<th scope=\"col\">sha256 (12)</th></tr></thead><tbody>{rows}</tbody></table></div>")
        self.page("reproduce.html", "Provenance and reproduce", "\n".join(parts), "reproduce.html",
                  "Commands to reproduce, and provenance of this site.")

    def build_search(self) -> None:
        seen: set[str] = set()
        lis = []
        for page, head, url, snip in sorted(self.index, key=lambda x: (x[2].split("#")[0], x[2])):
            if url in seen:
                continue
            seen.add(url)
            hay = html.escape((page + " " + head + " " + snip).lower())
            label = html.escape(head) if head != page else html.escape(page)
            lis.append(f"<li data-h=\"{hay}\"><a href=\"{html.escape(url)}\">{label}</a>"
                       f"<small>{html.escape(page)}: {html.escape(snip[:140])}</small></li>")
        body = ("<h1 id=\"search\">Search</h1>"
                "<p>Type to filter the index below (needs JavaScript). Without JavaScript the full index of "
                f"{len(lis)} pages and headings stays visible and every entry is a plain link.</p>"
                "<p><label for=\"q\">Filter the index</label><br><input id=\"q\" type=\"search\" autocomplete=\"off\"></p>"
                f"<p id=\"count\" aria-live=\"polite\"></p><ul class=\"hits\">{''.join(lis)}</ul>"
                f"<script>{SEARCH_JS}</script>")
        self.page("search.html", "Search", body, "search.html", "Index of all pages and headings.")


def build(out: pathlib.Path) -> Site:
    site = Site(out)
    site.build()
    return site


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "docs" / "site")
    args = ap.parse_args()
    site = build(args.out)
    n = sum(1 for _ in args.out.rglob("*.html"))
    print(f"wrote {n} pages, {len(site.used_figs)} figures to {args.out}")


if __name__ == "__main__":
    main()
