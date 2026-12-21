"""Enforcement of docs/APP_DATA_POLICY.md for the app and provider packages."""

from __future__ import annotations

import ast
import json
import logging
import pathlib
import re

import pytest

from axiom.app.uploads import parse_upload
from axiom.data.providers import PROVIDERS, MissingApiKeyError, ProviderError, ProviderRequestError
from axiom.data.providers.base import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCAN_DIRS = [ROOT / "axiom" / "app", ROOT / "axiom" / "data" / "providers"]
DATA_EXT = {
    ".csv",
    ".tsv",
    ".parquet",
    ".xlsx",
    ".xls",
    ".json",
    ".feather",
    ".pkl",
    ".npy",
    ".npz",
    ".h5",
    ".db",
    ".sqlite",
}
KEY = "policy-test-key-value"


def _is_num(n: ast.AST) -> bool:
    if isinstance(n, ast.UnaryOp):
        n = n.operand
    return isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)


def test_no_data_files_or_fixtures():
    found = []
    for d in SCAN_DIRS:
        for p in d.rglob("*"):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            if p.suffix.lower() in DATA_EXT or "fixture" in p.name.lower() or "sample" in p.name.lower():
                found.append(str(p.relative_to(ROOT)))
    assert not found, found


def test_no_literal_numeric_arrays():
    bad = []
    for d in SCAN_DIRS:
        for p in d.rglob("*.py"):
            for n in ast.walk(ast.parse(p.read_text())):
                if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and sum(_is_num(e) for e in n.elts) >= 5:
                    bad.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert not bad, bad


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_missing_key_raises(name, monkeypatch):
    cls = PROVIDERS[name]
    monkeypatch.delenv(cls.env_var, raising=False)
    called = []
    p = cls(
        client=httpx.Client(transport=httpx.MockTransport(lambda r: called.append(r) or httpx.Response(200, json={})))
    )
    with pytest.raises(MissingApiKeyError) as ei:
        p.fetch_series("ABC", "2020-01-01", "2020-01-31")
    assert cls.env_var in str(ei.value) and not called  # no request is made without a key


def _boom(kind):
    def h(req):
        if kind == "timeout":
            raise httpx.ConnectTimeout(f"timed out for {req.url}")
        return httpx.Response(kind, text=f"denied {req.url}")

    return h


@pytest.mark.parametrize("kind", [401, 403, 404, 500, "timeout"])
@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_failures_raise_and_leak_no_key(name, kind, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    cls = PROVIDERS[name]
    monkeypatch.setenv(cls.env_var, KEY)
    sec = f"{KEY}-sec" if cls.env_var_secondary else None
    if cls.env_var_secondary and sec:
        monkeypatch.setenv(cls.env_var_secondary, sec)
    p = cls(client=httpx.Client(transport=httpx.MockTransport(_boom(kind))))
    with pytest.raises(ProviderRequestError) as ei:
        p.fetch_series("ABC", "2020-01-01", "2020-01-31")
    e = ei.value
    assert KEY not in str(e) and KEY not in repr(e) and KEY not in repr(p)
    if sec:
        assert sec not in str(e) and sec not in repr(e) and sec not in repr(p)
    assert e.__cause__ is None and (e.__context__ is None or e.__suppress_context__)  # URL-bearing original not chained
    assert KEY not in caplog.text
    if sec:
        assert sec not in caplog.text


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_key_echoed_in_body_is_redacted(name, monkeypatch):
    cls = PROVIDERS[name]
    monkeypatch.setenv(cls.env_var, KEY)
    if cls.env_var_secondary:
        monkeypatch.setenv(cls.env_var_secondary, f"{KEY}-sec")
    body = {
        "error": f"bad key {KEY}",
        "Error Message": f"bad key {KEY}",
        "detail": KEY,
        "status": "error",
        "message": KEY,
    }
    p = cls(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=json.dumps(body).encode()))
        )
    )
    with pytest.raises(ProviderError) as ei:
        p.fetch_series("ABC", "2020-01-01", "2020-01-31")
    assert KEY not in str(ei.value)


def test_upload_provenance_attached():
    ds = parse_upload("x.csv", b"a,b\n1,2\n")
    pv = ds.provenance
    assert pv.filename == "x.csv" and len(pv.sha256) == 64 and pv.uploaded_at and (pv.rows, pv.cols) == (1, 2)


TOKEN_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?i)(api[_-]?key|api[_-]?token|apikey|secret|access[_-]?token)\"?\s*[:=]\s*[\"'][A-Za-z0-9_\-]{24,}[\"']"
    ),
    re.compile(r"(?i)[?&](api_key|apikey|api_token|apiKey|token)=[A-Za-z0-9]{24,}"),
]
SKIP_DIRS = {".venv", "third_party", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
TEXT_EXT = {
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".cfg",
    ".ini",
    ".yml",
    ".yaml",
    ".json",
    ".sh",
    ".env",
    ".html",
    ".js",
    ".ts",
}


def test_no_api_key_like_tokens_in_repo():
    hits = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_dir() or SKIP_DIRS & set(rel.parts) or rel.parts[:2] == ("data", "raw"):
            continue
        if p.suffix.lower() not in TEXT_EXT and p.name not in {".env", "Makefile"}:
            continue
        if p.stat().st_size > 5_000_000:
            continue
        text = p.read_text(errors="ignore")
        for pat in TOKEN_PATTERNS:
            if pat.search(text):
                hits.append(f"{rel}: {pat.pattern[:30]}")
    assert not hits, hits
