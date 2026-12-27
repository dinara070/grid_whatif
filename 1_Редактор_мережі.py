# -*- coding: utf-8 -*-
import copy
import json
import os

import pandas as pd
import streamlit as st

import gc_editor as ed
from gc_model import CONFIG_PATH, EDGES, NODES, TPS
from gc_telemetry import stop_store

st.set_page_config(page_title="Редактор мережі", layout="wide")
st.title("🛠️ Редактор мережі")
st.caption("Зміни спільні для всіх користувачів цього сервера. API після змін треба перезапустити.")
nodes, edges = copy.deepcopy(NODES), copy.deepcopy(EDGES)


def applied():
    stop_store()
    ed.reload_modules()
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state.clear()
    st.rerun()


def commit(change):
    try:
        change()
        ed.save(nodes, edges)
    except (ValueError, KeyError, TypeError) as ex:
        st.error(str(ex))
        return
    applied()


t1, t2, t3, t4 = st.tabs(["Підстанції (ТП)", "Лінії", "Додати / видалити", "Імпорт / експорт"])
with t1:
    cols = list(ed.LIMITS) + ["ctype"]
    df = st.data_editor(pd.DataFrame([{k: nodes[n][k] for k in cols} for n in TPS], index=TPS))
    if st.button("💾 Зберегти ТП"):
        def change():
            for n, row in df.to_dict("index").items():
                nodes[n].update({k: (str(v) if k == "ctype" else int(v) if k in ("cons", "prio", "kva") else float(v))
                                 for k, v in row.items()})
        commit(change)
with t2:
    ldf = st.data_editor(pd.DataFrame([{"len": e["len"], "cap": e["cap"], "tie": e["tie"]} for e in edges.values()],
                                      index=list(edges)), disabled=["tie"])
    if st.button("💾 Зберегти лінії"):
        def change():
            for k, row in ldf.to_dict("index").items():
                edges[k].update(len=float(row["len"]), cap=float(row["cap"]),
                                imax=float(row["cap"]) / (3 ** 0.5 * 10 * 0.95))
        commit(change)
with t3:
    with st.form("add"):
        st.subheader("Нова ТП")
        parent = st.selectbox("Живиться від", TPS)
        km = st.number_input("Довжина лінії, км", 0.05, 30.0, 1.0)
        load = st.number_input("Навантаження, МВт", 0.01, 5.0, 0.4)
        cons = st.number_input("Споживачів", 0, 5000, 150)
        prio = st.selectbox("Пріоритет", [1, 2, 3], index=1)
        kva = st.selectbox("Трансформатор, кВА", [250, 400, 630, 1000, 1250, 1600, 2500], index=2)
        ctype = st.text_input("Тип споживача", "Житловий сектор")
        if st.form_submit_button("➕ Додати ТП"):
            commit(lambda: ed.add_tp(nodes, edges, parent, km, load=load, cons=cons, prio=prio, kva=kva,
                                     ctype=ctype, pv=0.0, bess_mw=0.0, bess_mwh=0.0))
    a, b = st.columns(2)
    u, v = a.selectbox("Перемичка: від", TPS), b.selectbox("до", TPS, index=min(1, len(TPS) - 1))
    if a.button("➕ Додати перемичку"):
        commit(lambda: ed.add_tie(nodes, edges, u, v))
    ties = [k for k, e in edges.items() if e["tie"]]
    tie = a.selectbox("Наявна перемичка", ties)
    if a.button("🗑️ Видалити перемичку", disabled=not ties):
        commit(lambda: edges.pop(tie))
    victim = b.selectbox("Видалити кінцеву ТП", TPS)
    if b.button("🗑️ Видалити ТП"):
        commit(lambda: ed.delete_tp(nodes, edges, victim))
with t4:
    st.download_button("⬇️ Експорт мережі (JSON)", json.dumps(dict(nodes=nodes, edges=edges), ensure_ascii=False),
                       "network.json", "application/json")
    up = st.file_uploader("Імпорт JSON", type="json")
    if up and st.button("📥 Застосувати файл"):
        def change():
            data = json.loads(up.getvalue())
            nodes.clear(), nodes.update(data["nodes"])
            edges.clear(), edges.update(data["edges"])
        commit(change)
    if st.button("↩️ Повернути початкову мережу", disabled=not os.path.exists(CONFIG_PATH)):
        os.remove(CONFIG_PATH)
        applied()
