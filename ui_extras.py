# -*- coding: utf-8 -*-
"""Додаткові інструменти для кожної вкладки застосунку."""
import pandas as pd
import streamlit as st

import gc_service as service
from gc_model import ALL_ELEMS, DISTRICTS, NODES, TPS, Params, fmt_elem


def _csv(df, name):
    st.download_button("⬇️ CSV", df.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv",
                       key=f"csv_{name}")


def _head(title, key, label="▶️ Розрахувати"):
    st.divider()
    st.markdown(f"#### {title}")
    return st.button(label, key=key)


def scenario(P, sel):
    if _head("Коли ця аварія найнебезпечніша (24 години)", "x_hours") and sel:
        rows = []
        with st.spinner("Рахую 24 режими…"):
            for h in range(24):
                r = service.solve_c(Params(*P)._replace(hour=h, prof=(), pvp=()), tuple(sel))
                rows.append(dict(Година=h, МВт=float(r["unsup_mw"]), ENS=float(r["ens"])))
        df = pd.DataFrame(rows)
        worst = df.loc[df["ENS"].idxmax()]
        st.metric("Найгірша година", f"{int(worst['Година'])}:00", f"ENS {worst['ENS']:.1f} МВт·год", "off")
        st.line_chart(df, x="Година", y=["МВт", "ENS"])
        _csv(df, "hours")


def protection(P):
    if _head("Аудит захисту: усі елементи мережі", "x_audit"):
        rows = []
        bar = st.progress(0.0)
        for i, el in enumerate(ALL_ELEMS):
            faults, post, _, _ = service.fault_report(P, (el,))
            rows.append({"Елемент": el, "КЗ без захисту": int((faults["lvl"] == 2).sum()),
                         "Проблемні фідери після перемикань": int((post["lvl"] == 2).sum())})
            bar.progress((i + 1) / len(ALL_ELEMS))
        df = pd.DataFrame(rows).sort_values(["КЗ без захисту", "Проблемні фідери після перемикань"], ascending=False)
        st.dataframe(df, hide_index=True)
        _csv(df, "protection_audit")


def der(P):
    if _head("Скільки сонячної генерації витримає мережа", "x_pv"):
        rows = []
        with st.spinner("Перебираю масштаби PV (ясний полудень)…"):
            for k in (0, 0.5, 1, 1.5, 2, 3, 4, 5):
                p = Params(*P)._replace(pv_k=float(k), der=1, hour=12, ins=100.0, prof=(), pvp=())
                n = service.solve_c(p, (TPS[0],))["normal"]
                rows.append({"Масштаб PV": k, "U макс, о.е.": max(n["vm"].values()),
                             "Втрати, кВт": sum(n["pl_kw"].values())})
        df = pd.DataFrame(rows)
        st.line_chart(df, x="Масштаб PV", y="Втрати, кВт")
        st.dataframe(df, hide_index=True)
        _csv(df, "pv_hosting")


def oblast():
    if _head("Рейтинг районів за піковим навантаженням", "x_obl"):
        from gc_forecast import oblast_weather
        df, src, date = oblast_weather(service.day_key())
        st.caption(f"{date} · {src}")
        st.bar_chart(df, x="district", y="peak_mw")
        _csv(df, "districts")


def forecast(district):
    if _head("Погодинний план на завтра", "x_fc"):
        try:
            c = DISTRICTS[district]
            fc = service.forecast_load(c["lat"], c["lon"], service.day_key())
        except Exception as ex:                      # noqa: BLE001
            st.error(f"Прогноз недоступний: {ex}")
            return
        total = sum(NODES[n]["load"] for n in TPS)
        df = pd.DataFrame({"Година": range(24), "Навантаження, МВт": [k * total for k in fc["profile"]],
                           "T, °C": fc["temps"]})
        peak = df.loc[df["Навантаження, МВт"].idxmax()]
        st.metric("Пікова година", f"{int(peak['Година'])}:00", f"{peak['Навантаження, МВт']:.1f} МВт", "off")
        st.dataframe(df, hide_index=True)
        _csv(df, "plan_tomorrow")


def library(P):
    if _head("Топ-10 критичних елементів", "x_top"):
        df = service.scan_all(P)[0].sort_values("ens_mwh", ascending=False).head(10)
        st.bar_chart(df, x="id", y="ens_mwh")
        _csv(df, "top10")


def telemetry():
    if _head("Зведення по потоку", "x_tel", "📊 Показати"):
        from gc_telemetry import current_store
        store = current_store()
        data = store.summary() if store else {}
        if not data:
            st.info("Спочатку запустіть потік телеметрії.")
            return
        df = pd.DataFrame([{"Актив": a, "Пік, %": 100 * v["peak"], "Середнє, %": 100 * v["mean"],
                            "Час перевантаження, %": 100 * v["frac_over"]} for a, v in data.items()])
        st.dataframe(df.sort_values("Пік, %", ascending=False), hide_index=True)
        _csv(df, "telemetry_summary")


def failures(P):
    if _head("Хто зламається найімовірніше", "x_fail"):
        df = service.risk_table(P)[0].sort_values("p_h", ascending=False)
        st.bar_chart(df["cat"].value_counts())
        out = df[["id", "p_h", "cat", "reco"]].head(15)
        st.dataframe(out, hide_index=True)
        _csv(out, "failure_top")


def budget(P):
    st.divider()
    st.markdown("#### Планувальник ТО під бюджет")
    money = st.number_input("Бюджет, тис. $", 0, 5000, 100)
    effect = st.slider("Припущення: ТО зменшує ймовірність відмови на, %", 5, 80, 35)
    a, b, c = st.columns(3)
    cost = {"ТП": a.number_input("ТО ТП, тис. $", 1, 500, 5), "Лінія": b.number_input("ТО лінії, тис. $", 1, 500, 8),
            "ПС": c.number_input("ТО ПС, тис. $", 1, 2000, 40)}
    if st.button("▶️ Скласти план", key="x_budget"):
        df = service.risk_table(P)[0].copy()
        df["cost"] = df["type"].map(cost)
        df["saved"] = df["exp_ens"] * effect / 100
        df = df.sort_values("saved", key=lambda s: s / df["cost"], ascending=False)
        left, pick = money, []
        for i, r in df.iterrows():
            if r["saved"] > 0 and r["cost"] <= left:
                pick.append(i)
                left -= r["cost"]
        plan = df.loc[pick, ["id", "type", "cost", "saved"]]
        st.success(f"Обрано {len(plan)} активів на {money - left} тис. $; "
                   f"очікуваний недовідпуск менший на {plan['saved'].sum():.2f} МВт·год/рік.")
        st.dataframe(plan.assign(id=plan["id"].map(fmt_elem)), hide_index=True)
        _csv(plan, "maintenance_plan")
