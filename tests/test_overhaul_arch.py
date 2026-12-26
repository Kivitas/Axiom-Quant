"""Stable contract of the app's structure: route table, registry ids, import layering, a few exact values, and the
agreement evidence behind each de-duplication (docs/ARCHITECTURE.md, ARCH-05..09/16/17 in the architecture audit)."""

from __future__ import annotations

import ast
import itertools
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from axiom.app import analyses, kernel, simlab  # noqa: E402
from axiom.app import analyses_vol as av  # noqa: E402
from axiom.app.server import create_app  # noqa: E402
from axiom.core.special import bernoulli  # noqa: E402
from axiom.core.stats import wilson  # noqa: E402
from axiom.pricing import bs  # noqa: E402

PKG = pathlib.Path(__file__).resolve().parents[1] / "axiom"

ROUTES = """
/api/analyses GET
/api/analyses/{analysis_id}/run POST
/api/annotations/{sha} DELETE GET PUT
/api/compare POST
/api/datasets/{dataset_id} DELETE GET
/api/health GET
/api/indicators POST
/api/integrations/tradingview GET
/api/jobs GET
/api/jobs/{job_id} DELETE
/api/providers/batch-fetch POST
/api/providers/capabilities GET
/api/providers/{name}/fetch POST
/api/providers/{name}/key DELETE POST
/api/providers/{name}/search GET
/api/providers/{name}/test POST
/api/replay/sessions POST
/api/replay/sessions/{rid} DELETE GET
/api/replay/sessions/{rid}/orders POST
/api/replay/sessions/{rid}/step POST
/api/reports GET POST
/api/reports/{rid} DELETE GET
/api/reports/{rid}/export GET
/api/resample POST
/api/research/bundle POST
/api/saves GET POST
/api/saves/{save_id} DELETE GET
/api/saves/{save_id}/export GET
/api/saves/{save_id}/rerun POST
/api/simlab/run POST
/api/simlab/simulators GET
/api/state GET
/api/uploads POST
/api/watchlists GET POST
/api/watchlists/{wid} DELETE PUT
/api/webhooks/tradingview DELETE GET POST
/api/webhooks/tradingview/token DELETE POST
"""

ANALYSIS_IDS = """describe volatility regimes var_es evt forecast portfolio rmt paper_backtest rolling_beta lead_lag granger
cointegration kalman_hedge ou_fit pairs_spread pf_frontier pf_risk pf_hrp pf_black_litterman pf_factor st_historical
st_scenario st_reverse st_tail_dependence st_es_contribution rb_bootstrap rb_walkforward rb_trade_mc rb_kelly johansen_vecm
factor_grs_fmb har_rv dcc_garch iv_gmm_reg macro_recession_rules coherent_risk_cdar cdar_portfolio hurst variance_ratio
change_points entropy tail_diagnostics seasonality drawdowns acf_arch corr_network microstructure strategy_spa
sharpe_inference var_es_ebacktest conformal_volatility rv_estimators rv_cone
rv_volofvol rv_regimes chain_iv chain_parity chain_greeks chain_svi chain_localvol""".split()

SIMULATOR_IDS = """gbm heston rough_bergomi ising hawkes almgren_chriss order_book kyle glosten_milgrom amplitude_estimation
paper_trading strategy_tester option_payoff pairs_tester american_exotics_pricer rates_bond_lab sabr_smile_lab heston_qe_lab
manual_replay risk_of_ruin_sim kelly_sim""".split()


def test_route_table():
    paths = create_app().openapi()["paths"]
    got = {p: sorted(m.upper() for m in ops) for p, ops in paths.items()}
    assert got == {line.split()[0]: line.split()[1:] for line in ROUTES.strip().splitlines()}


def test_registry_ids_and_order():
    assert list(analyses.ANALYSES) == ANALYSIS_IDS
    assert list(simlab.SIMULATORS) == SIMULATOR_IDS
    assert type(analyses.ANALYSES) is dict and type(simlab.SIMULATORS) is dict


def test_pack_loader_rejects_duplicates():
    with pytest.raises(RuntimeError, match="duplicate analysis id"):
        kernel.load_packs({ANALYSIS_IDS[-1]: None}, "analyses_", "ANALYSES_EXT", "analysis")


def test_exact_values_through_the_api():
    c = TestClient(create_app(), base_url="http://127.0.0.1")
    csv = "date,close\n" + "".join(f"2021-{1 + i // 28:02d}-{1 + i % 28:02d},{100 * 2 ** (i % 2)}\n" for i in range(41))
    did = c.post("/api/uploads", files={"file": ("x.csv", csv.encode())}).json()["dataset_id"]
    r = c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "close"}).json()
    summary = dict(map(tuple, r["result"]["tables"][0]["rows"]))
    assert summary["n"] == 40 and summary["max"] == pytest.approx(math.log(2)) and summary["mean"] == pytest.approx(0)
    assert r["provenance"][-1]["code_version"] == kernel.CODE_VERSION
    s = c.post("/api/simlab/run", json={"simulator": "kelly_sim", "seed": 1})
    assert s.status_code == 200 and s.json()["banner"] == simlab.BANNER_PURE


# ------------------------------------------------------------------------------------------------ import layering
def _imports(path: pathlib.Path) -> set[str]:
    """Every imported module name, including function-local imports."""
    out: set[str] = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
    return out


def test_app_import_graph_is_acyclic():
    app = PKG / "app"
    files = {"axiom.app." + ".".join(p.relative_to(app).with_suffix("").parts).removesuffix(".__init__"): p
             for p in app.rglob("*.py")}
    graph = {m: (_imports(p) & set(files)) - {m} for m, p in files.items()}
    while leaves := [m for m, deps in graph.items() if not deps & set(graph)]:
        for m in leaves:
            del graph[m]
    assert not graph, f"import cycle among {sorted(graph)}"


def test_layers():
    for p in (PKG / "core").glob("*.py"):
        assert all(m.startswith("axiom.core") for m in _imports(p) if m.startswith("axiom.")), p.name
    packs = [p for p in (PKG / "app").glob("*.py") if p.name.startswith(("analyses_", "simlab_"))]
    assert not _imports(PKG / "app" / "kernel.py") & {"axiom.app.analyses", "axiom.app.simlab"}
    for p in packs:
        assert not _imports(p) & {"axiom.app.analyses", "axiom.app.simlab"}, f"{p.name} must import from kernel"


@pytest.mark.parametrize("mod", ["analyses_vol", "simlab_pairs", "simlab_replay", "simlab_risk", "routes.providers"])
def test_any_module_can_be_imported_first(mod):
    subprocess.run([sys.executable, "-c", f"import axiom.app.{mod}"], check=True, cwd=PKG.parent)


def test_wheel_discovers_the_route_subpackage():
    setuptools = pytest.importorskip("setuptools")
    assert "axiom.app.routes" in setuptools.find_packages(str(PKG.parent), include=["axiom*"])


# ------------------------------------------------------------------------------------------------ de-duplicated helpers
def test_wilson_and_bernoulli_known_values():
    z = 1.96
    assert wilson(0, 10) == pytest.approx((0.0, z * z / (10 + z * z)))
    assert all(math.isnan(v) for v in wilson(0, 0))
    lo, hi = wilson(3, 7)
    for p in (lo, hi):  # both ends solve the score equation
        assert (3 / 7 - p) ** 2 == pytest.approx(z * z * p * (1 - p) / 7)
    x = np.array([-800.0, -1.0, 0.0, 1e-7, 1.0, 800.0])
    want = [800.0, -1 / math.expm1(-1), 1.0, 1 - 5e-8, 1 / math.expm1(1), 0.0]
    assert np.allclose(bernoulli(x), want, rtol=1e-12, atol=0)


def test_app_and_library_black_scholes_agree_inside_the_domain_but_not_at_its_edges():
    """Why both are kept: delegating would change what the app returns for degenerate inputs."""
    grid = itertools.product([1.0, 100.0, 1e4], [0.5, 80.0, 130.0], [1e-6, 0.5, 30.0], [-0.02, 0.05], [0.0, 0.03], [1e-4, 0.2, 4.0])
    S, K, T, r, q, v = np.array(list(grid)).T
    for cp, fn, kind in ((1, bs.call, "call"), (-1, bs.put, "put")):
        assert np.allclose(av.bs_price(S, K, T, r, q, v, cp), fn(S, K, r, v, T, q), rtol=1e-12, atol=1e-12)
        g = av.bs_greeks(S, K, T, r, q, v, cp)
        assert np.allclose(g["theta"], bs.theta(S, K, r, v, T, kind, q=q), rtol=1e-10, atol=1e-10)
        assert np.allclose(g["rho"], bs.rho(S, K, r, v, T, kind, q=q), rtol=1e-12, atol=1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        assert np.isnan(av.bs_price(100.0, 100.0, 0.0, 0.0, 0.0, 0.2, 1))  # library: intrinsic value
        assert np.isnan(av.bs_price(100.0, 100.0, 1.0, 0.0, 0.0, float("nan"), 1))  # library: ValueError
    assert bs.call(100.0, 100.0, 0.0, 0.2, 0.0) == 0.0
    with pytest.raises(ValueError):
        bs.call(100.0, 100.0, 0.0, float("nan"), 1.0)


def test_provider_credentials_without_patching_private_methods():
    state = create_app().state.axiom
    state.keys.set("fred", "k" * 16)
    prov = state.provider("fred")
    assert "_resolve_key" not in vars(prov) and prov._resolve_key() == "k" * 16 and "kkkk" not in repr(prov)
