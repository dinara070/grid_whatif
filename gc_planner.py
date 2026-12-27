# -*- coding: utf-8 -*-
"""Планувальник нових перемичок: яка нова лінія найбільше зменшує недовідпуск при відмовах N-1.

Кожен варіант рахується в окремому процесі, щоб не змінювати топологію в застосунку.
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import pandas as pd

from gc_model import EDGES, GEO_KM, NODES, TPS


def candidates(limit=8):
    """Найкоротші можливі перемички між ТП різних фідерів, яких ще немає. -> [(u, v, км)]"""
    used = {frozenset((e["u"], e["v"])) for e in EDGES.values()}
    out = [(u, v, round(GEO_KM * math.dist((NODES[u]["x"], NODES[u]["y"]), (NODES[v]["x"], NODES[v]["y"])), 2))
           for u, v in combinations(TPS, 2)
           if NODES[u]["feeder"] != NODES[v]["feeder"] and frozenset((u, v)) not in used]
    return sorted(out, key=lambda c: c[2])[:limit]


def _run(P, tie):
    r = subprocess.run([sys.executable, os.path.abspath(__file__)], input=json.dumps([P, tie]),
                       capture_output=True, text=True, timeout=600, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if r.returncode:
        raise RuntimeError("Помилка розрахунку варіанта: " + r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def plan_ties(P, limit=8, cost_per_km=40.0):
    """Таблиця варіантів. cost_per_km - умовна вартість, тис. $/км (задайте свою)."""
    cands = candidates(int(limit))
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        res = list(ex.map(lambda t: _run(P, t), [None] + cands))
    base = res[0]
    rows = []
    for (u, v, km), r in zip(cands, res[1:]):
        gain, cost = base["ens"] - r["ens"], km * cost_per_km
        rows.append(dict(tie=f"{u}–{v}", length_km=km, cost_kusd=round(cost, 1), ens_before=base["ens"],
                         ens_after=r["ens"], gain_mwh=gain, gain_per_100kusd=100 * gain / cost,
                         customers_saved=base["cust"] - r["cust"]))
    return pd.DataFrame(rows).sort_values("gain_per_100kusd", ascending=False, ignore_index=True)


def _worker():
    P, tie = json.load(sys.stdin)
    P = tuple(tuple(x) if isinstance(x, list) else x for x in P)
    if tie:                                          # додати лінію ДО побудови мережі pandapower
        u, v, km = tie
        EDGES_ = sys.modules["gc_model"].EDGES
        EDGES_[f"{u}–{v}"] = dict(u=u, v=v, cap=5.0, tie=True, len=km, r=round(28.7 * 1.1 / 120, 4),
                                  x=0.09, c=280.0, imax=5.0 / (math.sqrt(3) * 10 * 0.95))
    from gc_powerflow import scan_all
    df = scan_all(P)[0]
    print(json.dumps(dict(ens=float(df["ens_mwh"].sum()), cust=int(df["cust"].sum()))))


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    _worker()
