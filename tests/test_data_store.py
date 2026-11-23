import pytest

from axiom.data import store


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "MANIFEST", tmp_path / "MANIFEST.json")
    src = tmp_path / "src.csv"
    src.write_text("date,x\n2020-01-01,1\n2020-01-02,.\n")
    return src


def test_fetch_pins_hash_and_reload_verifies(sandbox):
    p = store.fetch("demo.csv", sandbox.as_uri())
    e = store.manifest_entry("demo.csv")
    assert e["sha256"] == store.sha256_bytes(p.read_bytes()) and e["bytes"] == p.stat().st_size
    assert store.fetch("demo.csv", sandbox.as_uri()) == p  # second call: verified cache hit


def test_tampered_cache_is_rejected(sandbox):
    p = store.fetch("demo.csv", sandbox.as_uri())
    p.write_text("date,x\n2020-01-01,999\n")
    with pytest.raises(store.DataIntegrityError):
        store.fetch("demo.csv", sandbox.as_uri())


def test_upstream_change_is_not_silently_accepted(sandbox):
    store.fetch("demo.csv", sandbox.as_uri())
    (store.RAW_DIR / "demo.csv").unlink()
    sandbox.write_text("date,x\n2020-01-01,2\n")  # upstream revised its data
    with pytest.raises(store.DataIntegrityError):
        store.fetch("demo.csv", sandbox.as_uri())
    store.fetch("demo.csv", sandbox.as_uri(), refresh=True)  # deliberate re-pin works


def test_failed_download_raises_never_fabricates(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "MANIFEST", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    with pytest.raises(store.DataUnavailableError):
        store.fetch("nope.csv", (tmp_path / "does_not_exist.csv").as_uri())


def test_real_provenance_lists_pinned_hashes(sandbox):
    store.fetch("demo.csv", sandbox.as_uri())
    prov = store.provenance_for(["demo.csv"], note="unit")
    assert prov.synthetic is False and "demo.csv@" in prov.note
