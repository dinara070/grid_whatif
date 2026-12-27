import pytest
from fastapi.testclient import TestClient

import api
import gc_service as service
from gc_model import make_params


def test_duplicates_removed():
    assert service.validate_elements(["ТП-103", "ТП-103"]) == ("ТП-103",)


def test_unknown_element():
    with pytest.raises(ValueError):
        service.validate_elements(["ТП-999"])


def test_n2_pairs():
    df = service.scan_n2(make_params(), top=3)
    assert len(df) == 3 and df["ens_mwh"].is_monotonic_decreasing


def test_api_key(monkeypatch):
    monkeypatch.setenv("GRID_API_KEY", "secret")
    c = TestClient(api.app)
    assert c.get("/health").status_code == 401
    assert c.get("/health", headers={"X-API-Key": "secret"}).status_code == 200


def test_bad_telemetry_ignored():
    from gc_telemetry import LiveStore
    s = LiveStore("builtin", "", 0, "p", "", "", 1, 15, 0)
    s.ingest({"asset": "ТП-101", "loading": None})
    assert s.summary() == {}


def test_tie_planner():
    df = service.plan_ties(make_params(), limit=2)
    assert len(df) == 2 and (df["cost_kusd"] > 0).all()


def test_editor(tmp_path):
    import copy
    import gc_editor as ed
    from gc_model import EDGES, NODES
    nodes, edges = copy.deepcopy(NODES), copy.deepcopy(EDGES)
    name = ed.add_tp(nodes, edges, "ТП-105", 1.0, load=0.3, cons=50, prio=2, kva=630, ctype="Склад",
                     pv=0.0, bess_mw=0.0, bess_mwh=0.0)
    ed.save(nodes, edges, str(tmp_path / "n.json"))
    with pytest.raises(ValueError):
        ed.delete_tp(nodes, edges, "ТП-105")
    ed.delete_tp(nodes, edges, name)
    assert name not in nodes
