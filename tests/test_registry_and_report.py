import json

import pytest

from axiom.core.provenance import Provenance
from axiom.core.registry import code_version, load_run, record_run


def test_record_roundtrip_and_synthetic_label(tmp_path):
    prov = Provenance(synthetic=True, source="unit test", seed=7)
    rec = record_run("demo", {"a": 1}, {"x": [1.0, 2.0]}, prov, out_dir=tmp_path)
    again = load_run("demo", out_dir=tmp_path)
    assert again["run_id"] == rec["run_id"]
    assert again["provenance"]["synthetic"] is True
    assert "SYNTHETIC" in prov.label()
    assert json.loads((tmp_path / "demo.json").read_text())["metrics"]["x"] == [1.0, 2.0]


def test_run_id_depends_on_config_and_provenance(tmp_path):
    p1, p2 = Provenance(True, "s", 1), Provenance(True, "s", 2)
    a = record_run("d", {"a": 1}, {}, p1, out_dir=tmp_path)["run_id"]
    b = record_run("d", {"a": 2}, {}, p1, out_dir=tmp_path)["run_id"]
    c = record_run("d", {"a": 1}, {}, p2, out_dir=tmp_path)["run_id"]
    assert len({a, b, c}) == 3


def test_missing_run_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run("does_not_exist", out_dir=tmp_path)


def test_code_version_is_a_string():
    assert isinstance(code_version(), str) and code_version()
