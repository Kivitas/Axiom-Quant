"""Run a saved item again and compare the new answer with the saved one.

The stored request is repeated as it is; only the dataset ids change, because ids do not outlive a session. A dataset is
recognised by the hash of its table. The raw file or response hash is a fallback for finding it: the same bytes read with
other options give another table, and then ``dataset_match`` is false; it is also false, with a note, when the save records
no table hash to check against. The comparison ignores time stamps, ids and provenance where an answer keeps them (its top
level and each bundle section, never under a name the user chose),
compares numbers at relative tolerance 1e-9, and lists what the save did not keep as not compared.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from axiom.app import analyses, saves, simlab
from axiom.app.jobs import Task
from axiom.app.kernel import CODE_VERSION
from axiom.app.routes.common import check_json
from axiom.app.state import AppState, InvalidInputError, StoredDataset

REL_TOL = 1e-9
MAX_DIFFERENCES = 50
MAX_NOT_COMPARED = 50
ABSENT = "(absent)"
_IGNORED = frozenset({"computed_at", "retrieved_at", "uploaded_at", "dataset_id", "dataset_ids", "bundle_id", "provenance", "code_version"})
_METADATA_PATH = re.compile(r"(sections\[\d+\])?")  # where the ``_IGNORED`` keys are the server's own
_DATASET_ID = re.compile(r"\bds_[0-9a-f]{12}\b")


class DatasetMissingError(Exception):
    """No loaded dataset matches the one a save was computed from."""


@dataclass(frozen=True)
class Plan:
    task: Task
    saved: dict[str, Any]
    dataset_match: bool
    dataset_checked: bool  # false: no known mismatch, but a dataset could not be compared with the saved one
    notes: list[str]


def _task(save: dict[str, Any], request: dict[str, Any]) -> Task:
    kind = save.get("kind")
    body = {k: v for k, v in request.items() if k not in ("analysis", "annotations")}
    if kind in saves.SIM_KINDS:
        if request.get("simulator") not in simlab.SIMULATORS:
            raise InvalidInputError("this save does not name a simulator that this version has; it cannot be run again")
        return Task("simulation", "", body)
    if kind == "research_bundle":
        return Task("bundle", "", body)
    prov = [p for p in save.get("provenance") or [] if isinstance(p, dict)] if isinstance(save.get("provenance"), list) else []
    name = request.get("analysis") or next((p.get("analysis") for p in prov if p.get("kind") == "analysis"), None)
    if name == "compare":
        return Task("compare", "", body)
    if not isinstance(name, str) or name not in analyses.ANALYSES:
        raise InvalidInputError("this save does not name an analysis that this version has (chart drawings, for example, are not "
                                "computed); it cannot be run again")
    return Task("analysis", name, body)


def _dataset_refs(o: Any, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every object in the request that carries a ``dataset_id``."""
    if isinstance(o, dict):
        if isinstance(o.get("dataset_id"), str):
            found.append(o)
        for v in o.values():
            _dataset_refs(v, found)
    elif isinstance(o, list):
        for v in o:
            _dataset_refs(v, found)
    return found


def _find(saved_id: str, prov: dict[str, Any], loaded: list[StoredDataset]) -> tuple[StoredDataset | None, bool]:
    """The loaded dataset that is (or comes from) the saved one, and whether its table is known to be the same."""
    table, raw = prov.get("table_sha256"), prov.get("sha256")
    ordered = sorted(loaded, key=lambda d: d.id != saved_id)  # prefer the very same dataset if it is still loaded
    if table:
        hit = next((d for d in ordered if d.table_sha256 == table), None)
        if hit is not None:
            return hit, True
    hit = next((d for d in ordered if raw and d.provenance.get("sha256") == raw), None)
    return hit, False


def _same_table(ds: StoredDataset, prov: dict[str, Any]) -> bool:
    return bool(prov.get("table_sha256")) and ds.table_sha256 == prov["table_sha256"]


def plan(state: AppState, save_id: str, body: dict[str, Any]) -> Plan:
    unknown = sorted(set(body) - {"dataset_id"})
    if unknown:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, unknown))}")
    given = body.get("dataset_id")
    if given is not None and not isinstance(given, str):
        raise InvalidInputError("dataset_id must be a string")
    save = saves.load(save_id)
    stored = save.get("request")
    if not isinstance(stored, dict) or not isinstance(save.get("response"), dict):
        raise InvalidInputError("this save has no stored request and response; it cannot be run again")
    check_json(stored)
    task = _task(save, copy.deepcopy(stored))
    refs = _dataset_refs(task.body, [])
    ids = list(dict.fromkeys(r["dataset_id"] for r in refs))
    provs = {p["dataset_id"]: p for p in save.get("provenance") or []
             if isinstance(p, dict) and isinstance(p.get("dataset_id"), str) and "sha256" in p}
    notes: list[str] = []
    use: dict[str, tuple[StoredDataset, bool]] = {}
    if given is not None:
        if len(ids) != 1:
            raise InvalidInputError(f"dataset_id can replace the dataset of a save that used exactly one; this one used {len(ids)}")
        chosen = state.datasets.get(given)
        use[ids[0]] = chosen, _same_table(chosen, provs.get(ids[0], {}))
    else:
        loaded = state.datasets.list()
        missing = []
        for i in ids:
            ds, same = _find(i, provs.get(i, {}), loaded)
            if ds is None:
                p = provs.get(i, {})
                missing.append(f"{str(p.get('label') or i)[:80]!r} (table SHA-256 {str(p.get('table_sha256') or 'not recorded')[:12]})")
            else:
                use[i] = ds, same
        if missing:
            raise DatasetMissingError(f"the data this save was computed from is not loaded: {', '.join(missing)}. Load it again, or "
                                      "give the dataset_id of a loaded dataset to use instead (the result is then not a reproduction).")
    for r in refs:
        r["dataset_id"] = use[r["dataset_id"]][0].id
    unchecked = 0
    for i, (ds, same) in use.items():
        p = provs.get(i, {})
        if same:
            continue
        if not p.get("table_sha256") and p.get("sha256") in (None, ds.provenance.get("sha256")):
            unchecked += 1
            notes.append(f"the save records no table hash, so whether dataset {ds.label!r} is the table it was computed from could "
                         "not be checked: this is not counted as a reproduction")
        else:
            notes.append(f"dataset {ds.label!r} is not the table this save was computed from: this is a new result, not a reproduction")
    differ = sum(not same for _, same in use.values()) - unchecked
    return Plan(task, save, differ + unchecked == 0, differ > 0 or unchecked == 0, notes)


# ------------------------------------------------------------------------------------------------ comparison
def _short(v: Any) -> Any:
    if isinstance(v, str):
        return v if len(v) <= 200 else v[:200] + "..."
    if isinstance(v, list):
        return f"list of {len(v)}"
    return f"object with {len(v)} field(s)" if isinstance(v, dict) else v


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _of_session(v: Any) -> bool:
    """A block that describes the session (configurations tried so far), not the run."""
    return isinstance(v, dict) and v.get("session") is True


class _Comparison:
    def __init__(self) -> None:
        self.differences: list[dict[str, Any]] = []
        self.count = 0
        self.not_compared: list[str] = []
        self.n_not_compared = 0

    def differ(self, path: str, saved: Any, now: Any) -> None:
        self.count += 1
        if len(self.differences) < MAX_DIFFERENCES:
            self.differences.append({"path": path, "saved": _short(saved), "now": _short(now)})

    def skip(self, path: str) -> None:
        self.n_not_compared += 1
        if len(self.not_compared) < MAX_NOT_COMPARED:
            self.not_compared.append(path)

    def walk(self, path: str, a: Any, b: Any) -> None:
        if isinstance(a, dict) and str(a.get("omitted", "")).startswith("raw data") and isinstance(b, (dict, list)):
            if isinstance(b, list) and "length" in a and a["length"] != len(b):
                self.differ(f"{path}.length", a["length"], len(b))
            self.skip(path)
        elif isinstance(a, dict) and isinstance(b, dict):
            for k in [*a, *(k for k in b if k not in a)]:
                if k in _IGNORED and _METADATA_PATH.fullmatch(path):
                    continue
                here = f"{path}.{k}" if path else k
                if k not in a or k not in b:
                    self.differ(here, a.get(k, ABSENT), b.get(k, ABSENT))
                else:
                    self.walk(here, a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list):
            if any(_of_session(v) for v in (*a, *b)):
                a, b = ([v for v in side if not _of_session(v)] for side in (a, b))
                self.skip(f"{path} (counts of this session)")
            if len(a) != len(b):
                self.differ(f"{path}.length", len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                self.walk(f"{path}[{i}]", x, y)
        elif _is_number(a) and _is_number(b):
            if a != b and not math.isclose(a, b, rel_tol=REL_TOL, abs_tol=0.0):
                self.differ(path, a, b)
        elif isinstance(a, str) and isinstance(b, str):
            if a != b and _DATASET_ID.sub("ds", a) != _DATASET_ID.sub("ds", b):
                self.differ(path, a, b)
        elif type(a) is not type(b) or a != b:
            self.differ(path, a, b)


def finish(p: Plan, raw: bytes) -> dict[str, Any]:
    now = json.loads(raw)
    c = _Comparison()
    was = p.saved["response"]
    # the label of a bundle's dataset is its file name, not a result
    c.walk("", {k: v for k, v in was.items() if k != "label"}, {k: v for k, v in now.items() if k != "label"})
    code_match = p.saved.get("code_version") == CODE_VERSION
    notes = list(p.notes)
    if not code_match:
        notes.append(f"saved by code version {str(p.saved.get('code_version'))[:80]}; this is {CODE_VERSION}")
    if c.n_not_compared:
        notes.append(f"{c.n_not_compared} item(s) were not compared: raw data that the save did not keep, or counts of the session")
    return {"response": now, "comparison": {
        "dataset_match": p.dataset_match, "dataset_checked": p.dataset_checked, "code_match": code_match, "identical": c.count == 0, "differences": c.differences,
        "n_differences": c.count, "not_compared": c.not_compared, "n_not_compared": c.n_not_compared, "notes": notes}}
