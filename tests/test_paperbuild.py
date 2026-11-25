"""Tests for the number-bound paper builder (axiom.paper): resolution, failure modes, linter, idempotence, conditionals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from axiom.paper.build import BuildError, PaperBuilder
from axiom.paper.lint import lint_text
from axiom.paper.refs import RefError, apply_format, evaluate, parse_path, parse_ref, sig

ROOT = Path(__file__).resolve().parents[1]


def _rec(name: str, metrics: dict, **kw) -> dict:
    r = {
        "name": name,
        "run_id": kw.pop("run_id", "abc123def456"),
        "created_utc": "2026-01-01T00:00:00+00:00",
        "code_version": kw.pop("code_version", "deadbeefdeadbeef"),
        "environment": {},
        "provenance": {"synthetic": True, "seed": 7, "source": "test", "note": ""},
        "config": kw.pop("config", {"quick": False}),
        "metrics": metrics,
    }
    r.update(kw)
    return r


def _setup(tmp_path: Path, template: str, *, a=0.9, b=0.4, spec_extra=None, rec_kw=None, spec_records=None):
    res = tmp_path / "results"
    res.mkdir(exist_ok=True)
    (res / "toy.json").write_text(
        json.dumps(
            _rec("toy", {"a": a, "b": b, "n": 12, "tab": {"x|y": 0.125}, "xs": [1.0, 2.0, 5.0]}, **(rec_kw or {}))
        )
    )
    tdir = tmp_path / "templates"
    tdir.mkdir(exist_ok=True)
    (tdir / "p.tex.tmpl").write_text(template)
    spec = {
        "id": "toy_paper",
        "template": "p.tex.tmpl",
        "records": spec_records if spec_records is not None else {"toy": {}},
        "allowed_prose_numbers": ["2026"],
        "allowed_math_numbers": [],
        "allowed_words": [],
        "figures": {},
        "tables": {},
        "references": [{"key": "int", "text": "internal", "verified": True}],
    }
    spec.update(spec_extra or {})
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    return PaperBuilder(sp, results_dir=res, out_dir=tmp_path / "out", template_dir=tdir, figures_dir=tmp_path)


BODY = r"""\title{Toy}
\section{Result}
The value is {{rec:toy.metrics.a|sig3}} and the share is {{rec:toy.metrics.b|pct1}} ({{rec:toy.metrics.b|bp0}}).
\section{Limitations}
None beyond the record.
"""


# ---- references / formats
def test_path_grammar_and_filters():
    assert parse_path('.metrics.tab["x|y"][0]') == ["metrics", "tab", "x|y", 0]
    name, steps, filters = parse_ref('rec:toy.metrics.tab["x|y"]|pct1')
    assert (name, steps, filters) == ("toy", ["metrics", "tab", "x|y"], ["pct1"])
    rec = _rec("toy", {"xs": [1.0, 2.0, 5.0], "flags": [True, False, True], "d": {"u": 3.0, "v": 9.0}})
    f = lambda n: rec  # noqa: E731
    assert evaluate("rec:toy.metrics.xs[*]|sum|fix1", f)[1] == "8.0"
    assert evaluate("rec:toy.metrics.xs|max|int", f)[1] == "5"
    assert evaluate("rec:toy.metrics.flags|count_true", f)[1] == "2"
    assert evaluate("rec:toy.metrics.d|maxkey", f)[1] == "v"
    assert evaluate("rec:toy.metrics.d.v|div:rec:toy.metrics.d.u|fix2", f)[1] == "3.00"
    assert evaluate("rec:toy.metrics.xs[-1]|sig2", f)[1] == "5.0"


def test_formats():
    assert sig(11740.4, 3) == "11700"
    assert sig(0.000123456, 2) == "0.00012"
    assert sig(1.18e8, 3) == "1.18e8"
    assert apply_format(0.0523, "pct1") == "5.2%"
    assert apply_format(0.0021, "bp1") == "21.0 bp"
    assert apply_format(3.0, "int") == "3"
    with pytest.raises(RefError):
        apply_format(3.5, "int")


def test_unformatted_float_is_an_error():
    rec = _rec("toy", {"a": 0.123456789})
    with pytest.raises(RefError, match="unformatted float"):
        evaluate("rec:toy.metrics.a", lambda n: rec)


# ---- builder: resolution
def test_placeholder_resolution_all_outputs(tmp_path):
    b = _setup(tmp_path, BODY)
    out = b.build()
    assert "0.900" in out["tex"] and "40.0\\%" in out["tex"] and "4000 bp" in out["tex"]
    assert "0.900" in out["md"] and "40.0%" in out["md"]
    assert "{{" not in out["tex"] + out["md"] + out["html"]
    audit = json.loads(out["audit"])
    assert audit["bound_values"]["rec:toy.metrics.a|sig3"] == "0.900"
    assert audit["records"]["toy"]["run_id"] == "abc123def456"
    assert (tmp_path / "out" / "toy_paper" / "toy_paper.tex").exists()


def test_unresolved_placeholder_fails(tmp_path):
    with pytest.raises(BuildError, match="not found"):
        _setup(tmp_path, BODY.replace("metrics.a|sig3", "metrics.nope|sig3")).build()


def test_undeclared_record_fails(tmp_path):
    with pytest.raises(BuildError, match="not declared"):
        _setup(tmp_path, BODY.replace("rec:toy.metrics.b|pct1", "rec:other.metrics.b|pct1")).build()


def test_unformatted_float_in_template_fails(tmp_path):
    with pytest.raises(BuildError, match="unformatted float"):
        _setup(tmp_path, BODY.replace("metrics.a|sig3", "metrics.a")).build()


def test_missing_limitations_section_fails(tmp_path):
    with pytest.raises(BuildError, match="Limitations"):
        _setup(tmp_path, BODY.replace("Limitations", "Notes")).build()


def test_declared_record_must_be_used(tmp_path):
    b = _setup(tmp_path, "\\section{Limitations}\nNothing.\n")
    with pytest.raises(BuildError, match="never used"):
        b.build()


# ---- builder: stale / quick / missing
def test_missing_record_fails(tmp_path):
    with pytest.raises(BuildError, match="no recorded run"):
        _setup(tmp_path, BODY, spec_records={"toy": {}, "ghost": {}}).build()


def test_quick_record_fails(tmp_path):
    with pytest.raises(BuildError, match="quick"):
        _setup(tmp_path, BODY, rec_kw={"config": {"quick": True}}).build()


def test_dirty_record_fails_unless_allowed_and_is_disclosed(tmp_path):
    kw = {"code_version": "deadbeefdeadbeef+dirty"}
    with pytest.raises(BuildError, match="dirty"):
        _setup(tmp_path, BODY, rec_kw=kw).build()
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    ok = _setup(ok_dir, BODY + "{{provenance}}\n", rec_kw=kw, spec_records={"toy": {"allow_dirty": True}}).build()
    assert "deadbeefde+dirty" in ok["md"]  # the provenance table discloses the dirty code version


def test_pin_mismatch_and_version_mismatch_fail(tmp_path):
    with pytest.raises(BuildError, match="stale: run_id"):
        _setup(tmp_path, BODY, spec_records={"toy": {"run_id": "000000000000"}}).build()
    (tmp_path / "v").mkdir()
    with pytest.raises(BuildError, match="stale: code_version"):
        _setup(tmp_path / "v", BODY, spec_records={"toy": {"code_version": "ffff"}}).build()
    (tmp_path / "w").mkdir()
    b = _setup(tmp_path / "w", BODY)
    b.expected_code_version = "123456"
    with pytest.raises(BuildError, match="required"):
        b.build()


def test_optional_record_missing_is_reported_not_fatal(tmp_path):
    tpl = BODY + "{{if exists rec:ghost}}\nGhost data exist.\n{{else}}\nNo ghost data.\n{{endif}}\n"
    tpl = tpl.replace("\\section{Limitations}", "\\section{Limitations}")
    out = _setup(tmp_path, tpl, spec_records={"toy": {}, "ghost": {"optional": True}}).build()
    assert "No ghost data." in out["md"] and "Ghost data exist." not in out["md"]
    assert "ghost" in json.loads(out["audit"])["optional_unavailable"]


# ---- the no-hand-typed-numbers linter
def test_linter_catches_planted_number(tmp_path):
    planted = BODY.replace("The value is", "In 37 trials the value is")
    with pytest.raises(BuildError, match="bare number '37'"):
        _setup(tmp_path, planted).build()


def test_linter_catches_number_word_and_citation_like_text(tmp_path):
    with pytest.raises(BuildError, match="number word 'Seven'"):
        _setup(tmp_path, BODY.replace("The value is", "Seven times the value is")).build()
    (tmp_path / "c").mkdir()
    with pytest.raises(BuildError, match="citation-like"):
        _setup(tmp_path / "c", BODY.replace("The value", "Smith et al. found the value")).build()


def test_linter_whitelist_years_and_unv_text(tmp_path):
    ok = BODY.replace("The value is", "Since 2026 the value is {{unv:reported widely}}, and")
    out = _setup(tmp_path, ok).build()
    assert "UNVERIFIED" in out["tex"] and "UNVERIFIED" in out["md"]
    (tmp_path / "n").mkdir()
    with pytest.raises(BuildError, match="bare number '1999'"):
        _setup(tmp_path / "n", BODY.replace("The value is", "In 1999 the value is")).build()


def test_linter_math_numbers_need_whitelist(tmp_path):
    with pytest.raises(BuildError, match="number in math"):
        _setup(tmp_path, BODY.replace("The value", "With $x^2$ the value")).build()
    (tmp_path / "m").mkdir()
    out = _setup(
        tmp_path / "m", BODY.replace("The value", "With $x^2$ the value"), spec_extra={"allowed_math_numbers": ["2"]}
    ).build()
    assert "$x^2$" in out["md"]


def test_linter_covers_captions_and_table_cells(tmp_path):
    bad_tab = {
        "t": {"caption": "A table of 99 things", "columns": ["a"], "align": "l", "rows": [{"cells": ["x"]}]},
    }
    with pytest.raises(BuildError, match="table t caption"):
        _setup(tmp_path, BODY + "{{tab:t}}\n", spec_extra={"tables": bad_tab}).build()
    (tmp_path / "c").mkdir()
    bad_cell = {"t": {"caption": "ok", "columns": ["a"], "align": "l", "rows": [{"cells": ["5 apples"]}]}}
    with pytest.raises(BuildError, match="table t cell"):
        _setup(tmp_path / "c", BODY + "{{tab:t}}\n", spec_extra={"tables": bad_cell}).build()


def test_lint_text_unit():
    v = lint_text(r"We ran 12 seeds, \label{x1} and $\lambda_1 + x^2$ \cite{k2}.", "w", set(), set(), set())
    assert {x.token for x in v} == {"12", "2"}  # subscript index _1 is an identifier; exponent 2 is not
    assert not lint_text("I0 and rv21 and p99 are identifiers", "w", set(), set(), set())


def test_tables_and_figures_render_from_records(tmp_path):
    (tmp_path / "f.png").write_bytes(b"\x89PNG")
    spec_extra = {
        "figures": {"f": {"file": "f.png", "record": "toy", "caption": "Value {{rec:toy.metrics.a|fix1}}."}},
        "tables": {
            "t": {
                "caption": "Table of values.",
                "columns": ["key", "value"],
                "align": "lr",
                "rows": [
                    {
                        "foreach": [{"k": "a", "label": "alpha"}, {"k": "b", "label": "beta"}],
                        "cells": ["<<label>>", "{{rec:toy.metrics.<<k>>|fix2}}"],
                    }
                ],
            }
        },
    }
    out = _setup(
        tmp_path, BODY + "{{tab:t}}\n{{fig:f}}\nSee {{tabref:t}} and {{figref:f}}.\n", spec_extra=spec_extra
    ).build()
    assert "| alpha | 0.90 |" in out["md"] and "| beta | 0.40 |" in out["md"]
    assert "\\includegraphics" in out["tex"] and "Table 1" in out["md"] and "Figure 1" in out["md"]
    assert "Source: record toy, run abc123def456" in out["md"]
    assert "<table>" in out["html"]


def test_figure_file_missing_fails(tmp_path):
    spec_extra = {"figures": {"f": {"file": "nope.png", "record": "toy", "caption": "c"}}}
    with pytest.raises(BuildError, match="figure file missing"):
        _setup(tmp_path, BODY + "{{fig:f}}\n", spec_extra=spec_extra).build()


# ---- idempotence and conditional prose
def test_two_builds_are_byte_identical(tmp_path):
    b1 = _setup(tmp_path, BODY + "{{provenance}}\n{{references}}\n")
    o1 = b1.build()
    files1 = {p.name: p.read_bytes() for p in (tmp_path / "out" / "toy_paper").iterdir()}
    b2 = _setup(tmp_path, BODY + "{{provenance}}\n{{references}}\n")
    o2 = b2.build()
    files2 = {p.name: p.read_bytes() for p in (tmp_path / "out" / "toy_paper").iterdir()}
    assert o1 == o2 and files1 == files2 and len(files1) == 4


COND = BODY + (
    "{{if rec:toy.metrics.a > rec:toy.metrics.b}}\nThe first quantity is larger.\n"
    "{{elif rec:toy.metrics.a == rec:toy.metrics.b}}\nThey are equal.\n"
    "{{else}}\nThe first quantity is smaller.\n{{endif}}\n"
    "{{if rec:toy.metrics.xs|max >= 5}}\nThe maximum reaches the bar.\n{{endif}}\n"
    '{{if rec:toy.metrics.tab["x|y"] < rec:toy.metrics.b and rec:toy.metrics.n != 0}}\nBoth hold.\n{{endif}}\n'
)


def test_conditional_prose_flips_with_data(tmp_path):
    hi_dir = tmp_path / "hi"
    hi_dir.mkdir()
    out_hi = _setup(hi_dir, COND, a=0.9, b=0.4).build()["md"]
    lo_dir = tmp_path / "lo"
    lo_dir.mkdir()
    out_lo = _setup(lo_dir, COND, a=0.1, b=0.4).build()["md"]
    eq_dir = tmp_path / "eq"
    eq_dir.mkdir()
    out_eq = _setup(eq_dir, COND, a=0.4, b=0.4).build()["md"]
    assert "The first quantity is larger." in out_hi and "smaller" not in out_hi
    assert "The first quantity is smaller." in out_lo and "larger" not in out_lo
    assert "They are equal." in out_eq
    assert "Both hold." in out_hi


def test_untaken_branch_is_still_linted_and_validated(tmp_path):
    bad = BODY + "{{if rec:toy.metrics.a > rec:toy.metrics.b}}\nFine.\n{{else}}\nBut 42 here.\n{{endif}}\n"
    with pytest.raises(BuildError, match="bare number '42'"):
        _setup(tmp_path, bad).build()
    (tmp_path / "x").mkdir()
    bad2 = (
        BODY
        + "{{if rec:toy.metrics.a > rec:toy.metrics.b}}\nFine.\n{{else}}\n{{rec:toy.metrics.zzz|sig2}}\n{{endif}}\n"
    )
    out = _setup(tmp_path / "x", bad2).build()  # branch not taken: resolves lazily, syntax already validated
    assert "Fine." in out["md"]


def test_structure_errors(tmp_path):
    with pytest.raises(BuildError, match="without endif"):
        _setup(tmp_path, BODY + "{{if rec:toy.metrics.a > rec:toy.metrics.b}}\nx\n").build()
    (tmp_path / "e").mkdir()
    with pytest.raises(BuildError, match="endif without if"):
        _setup(tmp_path / "e", BODY + "{{endif}}\n").build()


# ---- the real papers build from the real records (skipped if records are absent)
@pytest.mark.skipif(not (ROOT / "benchmarks" / "results" / "p6lob_proofs.json").exists(), reason="no recorded runs")
def test_shipped_papers_build_and_are_stable(tmp_path):
    specs = sorted((ROOT / "papers" / "specs").glob("*.json"))
    assert len(specs) == 3
    first = {}
    for sp in specs:
        out = PaperBuilder(sp, out_dir=tmp_path).build()
        assert "UNVERIFIED" in out["md"] and "Limitations" in out["md"]
        first[sp.stem] = out
    for sp in specs:
        assert PaperBuilder(sp, out_dir=tmp_path).build() == first[sp.stem]
