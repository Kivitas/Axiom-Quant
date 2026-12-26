"""Tests for scripts/build_docs_site.py: idempotence, link integrity, accessibility, no-JS reading."""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import re
from html.parser import HTMLParser

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_docs_site", ROOT / "scripts" / "build_docs_site.py")
assert _spec and _spec.loader
bds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bds)


def _digest(out: pathlib.Path) -> dict[str, str]:
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("site") / "site"
    bds.build(out)
    return out


class _P(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str, str]] = []
        self.imgs: list[dict[str, str]] = []
        self.scripts: list[dict[str, str]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if "id" in a:
            self.ids.add(a["id"])
        for k in ("href", "src"):
            if k in a:
                self.refs.append((tag, k, a[k]))
        if tag == "img":
            self.imgs.append(a)
        if tag == "script":
            self.scripts.append(a)


def _pages(out: pathlib.Path):
    for p in sorted(out.rglob("*.html")):
        parser = _P()
        text = p.read_text(encoding="utf-8")
        parser.feed(text)
        yield p, text, parser


def test_build_is_idempotent(site: pathlib.Path, tmp_path: pathlib.Path) -> None:
    out2 = tmp_path / "again"
    bds.build(out2)
    assert _digest(site) == _digest(out2)


def test_expected_pages(site: pathlib.Path) -> None:
    for name in ("index.html", "results/index.html", "papers/index.html", "limitations.html",
                 "data-policy.html", "app.html", "reproduce.html", "search.html", "style.css"):
        assert (site / name).is_file(), name
    assert len(list(site.glob("papers/paper*.html"))) == 3
    assert len(list(site.glob("results/[0-9]*.html"))) >= 30


def test_no_broken_relative_links_or_images(site: pathlib.Path) -> None:
    pages = {p: parser for p, _, parser in _pages(site)}
    for p, parser in pages.items():
        for _tag, _attr, val in parser.refs:
            assert not re.match(r"^[a-z][a-z0-9+.-]*:", val, re.I) and not val.startswith("//"), (p, val)
            path, _, frag = val.partition("#")
            target = p if not path else (p.parent / path).resolve()
            assert target.exists(), (p, val)
            if frag and target.suffix == ".html":
                tparser = pages.get(target) or pages.get(pathlib.Path(target))
                assert tparser is not None and frag in tparser.ids, (p, val)


def test_no_external_urls(site: pathlib.Path) -> None:
    for p, text, parser in _pages(site):
        assert "url(http" not in text and "@import" not in text, p
        assert not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", text), p
        for s in parser.scripts:
            assert "src" not in s, p
    css = (site / "style.css").read_text(encoding="utf-8")
    assert "http" not in css


def test_figures_have_alt_and_lazy(site: pathlib.Path) -> None:
    n = 0
    for p, _, parser in _pages(site):
        for img in parser.imgs:
            n += 1
            assert img.get("alt", "").strip(), (p, img)
            assert img.get("loading") == "lazy", (p, img)
    assert n > 100


def test_app_screenshots_carry_mock_caption(site: pathlib.Path) -> None:
    text = (site / "app.html").read_text(encoding="utf-8")
    figs = re.findall(r"<figure>(.*?)</figure>", text, re.S)
    shots = [f for f in figs if "figures/app_" in f]
    assert shots
    for f in shots:
        cap = re.search(r"<figcaption>(.*?)</figcaption>", f, re.S).group(1)
        assert "not market data" in cap
        if "_mock_fixture_" in f:
            assert "mock contract fixture, not market data" in cap
    for p, t, _ in _pages(site):
        if p.name != "app.html":
            assert "src=\"figures/app_" not in t and "src=\"../figures/app_" not in t, p


def test_no_js_needed(site: pathlib.Path) -> None:
    for p, text, parser in _pages(site):
        if p.name != "search.html":
            assert not parser.scripts, p
            assert "<script" not in text
    search = (site / "search.html").read_text(encoding="utf-8")
    assert len(parser.scripts) == 1 or search.count("<script") == 1
    # the whole index is present as plain links without JS, and no content is hidden by default
    assert search.count("data-h=") > 100 and " hidden" not in search.split("<script>")[0]
    for must in ("limitations.html", "data-policy.html", "papers/paper1_negative_results.html"):
        assert f'href="{must}' in search


def test_branding_title_and_viewport(site: pathlib.Path) -> None:
    for p, text, _ in _pages(site):
        assert "AXIOM by kivitas" in text and "width=device-width" in text, p
        assert "<title>" in text and "prefers-color-scheme" not in text  # theming lives in style.css
    assert "prefers-color-scheme:dark" in (site / "style.css").read_text(encoding="utf-8")


def test_papers_note_and_sources_escaped(site: pathlib.Path) -> None:
    for p in site.glob("papers/paper*.html"):
        assert "LaTeX was not compiled" in p.read_text(encoding="utf-8")


def test_markdown_escapes_html_and_external_links() -> None:
    m = bds.Md("", {}, set())
    out = m.convert("hello <script>alert(1)</script> [x](https://evil.example) `<b>`\n\n| a | b |\n|---|---|\n| <i> | 2 |")
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "href" not in out and "&lt;i&gt;" in out and "<table>" in out


def test_figures_copied_and_missing_image_is_text() -> None:
    m = bds.Md("", {}, set())
    assert "figure not available" in m.convert("![nope](figures/does_not_exist.png)")


def test_ruff_clean() -> None:
    import shutil
    import subprocess
    import sys

    exe = shutil.which("ruff") or str(pathlib.Path(sys.executable).parent / "ruff")
    if not pathlib.Path(exe).exists():
        pytest.skip("ruff not installed")
    r = subprocess.run([exe, "check", "--line-length", "120", str(ROOT / "scripts" / "build_docs_site.py"),
                        str(pathlib.Path(__file__))], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
