# -*- coding: utf-8 -*-
"""Редагування мережі: операції над копією (nodes, edges), перевірка та збереження в network.json."""
import json
import math
import os
import subprocess
import sys
import tempfile

from gc_model import CONFIG_PATH, GEO_KM

LIMITS = dict(load=(0.01, 5), cons=(0, 5000), prio=(1, 3), kva=(100, 2500), pv=(0, 5), bess_mw=(0, 5), bess_mwh=(0, 20))


def make_edge(u, v, length, cap=5.0, sect=120, tie=False):
    return dict(u=u, v=v, cap=float(cap), tie=tie, len=round(float(length), 2), r=round(28.7 * 1.1 / sect, 4),
                x=0.09, c=280.0, imax=cap / (math.sqrt(3) * 10 * 0.95))


def add_tp(nodes, edges, parent, length, **params):
    """Нова ТП, підключена відгалуженням від наявної ТП. Повертає її ID."""
    if nodes.get(parent, {}).get("type") != "tp":
        raise ValueError("нову ТП можна приєднати лише до наявної ТП")
    num = 1 + max(int(n.split("-")[1]) for n, d in nodes.items() if d["type"] == "tp")
    name, p = f"ТП-{num}", nodes[parent]
    x, y = p["x"], p["y"] + 0.45
    while any(math.dist((x, y), (d["x"], d["y"])) < 0.3 for d in nodes.values()):
        y += 0.45
    nodes[name] = dict(type="tp", x=x, y=y, feeder=p["feeder"], **params)
    edges[f"{parent}–{name}"] = make_edge(parent, name, length)
    return name


def delete_tp(nodes, edges, name):
    """Видаляє кінцеву ТП разом з її лініями."""
    if nodes.get(name, {}).get("type") != "tp":
        raise ValueError("можна видалити лише ТП")
    if any(e["u"] == name and not e["tie"] for e in edges.values()):
        raise ValueError(f"{name} живить інші ТП: спочатку видаліть їх")
    del nodes[name]
    for k in [k for k, e in edges.items() if name in (e["u"], e["v"])]:
        del edges[k]


def add_tie(nodes, edges, u, v):
    if u == v or any({e["u"], e["v"]} == {u, v} for e in edges.values()):
        raise ValueError("такі вузли вже з'єднані або збігаються")
    km = GEO_KM * math.dist((nodes[u]["x"], nodes[u]["y"]), (nodes[v]["x"], nodes[v]["y"]))
    edges[f"{u}–{v}"] = make_edge(u, v, max(km, 0.1), tie=True)


def validate(nodes, edges):
    tps = [n for n, d in nodes.items() if d["type"] == "tp"]
    if not tps:
        raise ValueError("у мережі немає жодної ТП")
    for n in tps:
        for k, (lo, hi) in LIMITS.items():
            v = nodes[n][k]
            if v is None or not lo <= v <= hi:
                raise ValueError(f"{n}: {k} має бути в межах {lo}–{hi}")
        if (nodes[n]["bess_mw"] > 0) != (nodes[n]["bess_mwh"] > 0):
            raise ValueError(f"{n}: для АБ задайте і МВт, і МВт·год (або обидва 0)")
        if sum(e["v"] == n and not e["tie"] for e in edges.values()) != 1:
            raise ValueError(f"{n}: потрібне рівно одне нормальне живлення")
    for k, e in edges.items():
        if not (e["len"] and 0.05 <= e["len"] <= 30 and e["cap"] and 0.5 <= e["cap"] <= 20):
            raise ValueError(f"{k}: довжина 0.05–30 км, пропускна здатність 0.5–20 МВт")


def save(nodes, edges, path=CONFIG_PATH):
    """Перевіряє, пробно рахує режим в окремому процесі і лише тоді замінює конфігурацію."""
    validate(nodes, edges)
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=os.path.dirname(os.path.abspath(path)))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(dict(nodes=nodes, edges=edges), f, ensure_ascii=False, indent=1)
    code = ("from gc_powerflow import solve_c; from gc_model import make_params, TPS; "
            "assert solve_c(make_params(), (TPS[0],))['normal']['conv'], 'режим не сходиться'")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, errors="replace",
                       cwd=os.path.dirname(os.path.abspath(__file__)), env=dict(os.environ, GRID_CONFIG=tmp))
    if r.returncode:
        os.remove(tmp)
        raise ValueError("пробний розрахунок не пройшов: " + r.stderr[-300:])
    os.replace(tmp, path)


def reload_modules():
    """Забуває завантажені модулі gc_*, щоб наступний імпорт побудував нову мережу."""
    for m in [m for m in sys.modules if m.startswith("gc_")]:
        del sys.modules[m]
