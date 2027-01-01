import html, os, time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from astro_ai import MODEL_FILE, BASE, Monitor, clean, load_data, train_once

st.set_page_config(page_title="Astronaut Health Monitor", layout="wide")

COLORS = {"ok": "#2e7d32", "watch": "#f9a825", "caution": "#ef6c00", "warning": "#d84315", "critical": "#b71c1c"}
TRAIN_FILE, TEST_FILE = "training.csv", "test.csv"
TICKS, ONSETS = 24, [5, 8, 11]


@st.cache_resource(show_spinner="Preparing the AI model (first visit only, about a minute)...")
def get_bundle():
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            pass
    return train_once(TRAIN_FILE, fast=True, do_cv=False)


@st.cache_data
def get_test():
    return clean(load_data(TEST_FILE))


def build_timeline(df, case, onset, seed):
    nom = df[df["case"] == "nominal"]
    if case == "nominal":
        return nom.sample(TICKS, replace=len(nom) < TICKS, random_state=seed)
    pre = nom.sample(onset, replace=len(nom) < onset, random_state=seed)
    sub = df[df["case"] == case]
    if "severity" in sub.columns:
        sub = sub.sort_values("severity")
    idx = np.linspace(0, len(sub) - 1, TICKS - onset).astype(int)
    return pd.concat([pre, sub.iloc[idx]])


def card(a, vit):
    c = COLORS.get(a["status"], "#777")
    flags = []
    if a["early_warning"]:
        flags.append("EARLY WARNING")
    if a["anomaly"]:
        flags.append("ANOMALY")
    flags += ["sensor: " + s for s in a["sensor_faults"]]
    ok = a["status"] == "ok"
    why = "" if ok else "".join(f"<li>{html.escape(r)}</li>" for r in a["reasons"])
    act = "All clear" if ok else html.escape(a["action"])
    return (
        f"<div style='border-left:8px solid {c};padding:10px 14px;border-radius:8px;background:rgba(128,128,128,.12)'>"
        f"<b>{html.escape(str(a['astronaut']))}</b> "
        f"<span style='background:{c};color:#fff;padding:2px 10px;border-radius:99px;font-size:.8rem'>{a['status'].upper()}</span><br>"
        f"<b>{html.escape(a['case'].replace('_', ' '))}</b> ({a['confidence']:.0%})<br>"
        f"<small>HR {vit['hr']:.0f} | SpO2 {vit['spo2']:.1f}% | RR {vit['rr']:.0f} | HRV {vit['hrv']:.0f} | Skin {vit['skin_temp']:.1f}C</small><br>"
        f"<small><b>{html.escape(' | '.join(flags))}</b></small>"
        f"<ul style='margin:6px 0 0 16px;font-size:.85rem'>{why}</ul><small>{act}</small></div>"
    )


def play(df, bundle, crew, speed):
    names = [f"Astronaut-{i + 1}" for i in range(len(crew))]
    recs = {n: build_timeline(df, c, ONSETS[i % 3], 7 + i)[BASE].to_dict("records")
            for i, (n, c) in enumerate(zip(names, crew))}
    mon = Monitor(bundle)
    cols = st.columns(len(names))
    slots = [c.empty() for c in cols]
    hr_ch = [c.empty() for c in cols]
    sp_ch = [c.empty() for c in cols]
    env = st.empty()
    st.subheader("Alert log")
    log_slot = st.empty()
    prog = st.progress(0)
    hist = {n: {"Heart rate": [], "SpO2": []} for n in names}
    last, log = {}, []
    for t in range(TICKS):
        for i, n in enumerate(names):
            rec = recs[n][t]
            a = mon.step(n, rec)
            slots[i].markdown(card(a, rec), unsafe_allow_html=True)
            hist[n]["Heart rate"].append(rec["hr"])
            hist[n]["SpO2"].append(rec["spo2"])
            hr_ch[i].line_chart(pd.DataFrame({"Heart rate": hist[n]["Heart rate"]}), height=110)
            sp_ch[i].line_chart(pd.DataFrame({"SpO2": hist[n]["SpO2"]}), height=110)
            if last.get(n) != a["status"]:
                last[n] = a["status"]
                if a["status"] != "ok":
                    log.insert(0, f"tick {t} | {n} | **{a['status'].upper()}** | "
                                  f"{a['case'].replace('_', ' ')} ({a['confidence']:.0%})")
        r0 = recs[names[0]][t]
        env.markdown(f"**Environment (Astronaut-1 module):** CO2 {r0['co2_mmhg']:.1f} mmHg | O2 {r0['o2_pct']:.1f}% | "
                     f"pressure {r0['pressure_kpa']:.1f} kPa | temp {r0['temp_c']:.1f} C | "
                     f"dose rate {r0['dose_rate_usv_h']:.0f} uSv/h | cumulative {r0['cumulative_msv']:.0f} mSv")
        log_slot.markdown("\n\n".join(log[:12]) if log else "No alerts yet.")
        prog.progress((t + 1) / TICKS)
        time.sleep(1.0 / speed)
    st.success("Scenario finished. Change the astronauts above and press Run to replay.")


def manual_tab(df, bundle):
    st.write("Pick a condition and severity to start from a realistic reading, then move the sliders and watch the AI react.")
    cases = [str(c) for c in bundle["classes"]]
    c1, c2 = st.columns(2)
    case = c1.selectbox("Start from", cases, index=cases.index("nominal") if "nominal" in cases else 0)
    sev = c2.slider("Severity", 0.0, 1.0, 0.8, 0.1)
    sub = df[df["case"] == case]
    if sub.empty:
        st.warning("No example rows for this condition in the demo data.")
        return
    if "severity" in sub.columns:
        sub = sub.sort_values("severity")
    base = sub.iloc[int(round(sev * (len(sub) - 1)))][BASE].to_dict()
    sliders = [("hr", "Heart rate", 30, 200), ("spo2", "SpO2 %", 70, 100), ("rr", "Breaths/min", 6, 45),
               ("hrv", "HRV", 5, 120), ("skin_temp", "Skin temp C", 30, 40), ("co2_mmhg", "Cabin CO2 mmHg", 1, 15),
               ("o2_pct", "Cabin O2 %", 15, 23), ("pressure_kpa", "Pressure kPa", 60, 105),
               ("dose_rate_usv_h", "Dose rate uSv/h", 0, 700), ("ear", "Eye aspect ratio", 0.05, 0.45),
               ("blink_per_min", "Blinks/min", 0, 40), ("yawns_per_min", "Yawns/min", 0, 5)]
    row, cols = dict(base), st.columns(3)
    for i, (k, label, lo, hi) in enumerate(sliders):
        v = float(min(max(base[k], lo), hi))
        row[k] = cols[i % 3].slider(label, float(lo), float(hi), v, step=float((hi - lo) / 200),
                                    key=f"{case}_{sev}_{k}")
    row["drowsy"] = 1 if row["ear"] < 0.20 else 0
    mon = Monitor(bundle)
    mon.step("you", row)
    st.markdown(card(mon.step("you", row), row), unsafe_allow_html=True)


st.title("Astronaut Health Monitor")
st.caption("Simulated data and placeholder thresholds. Not a medical device.")

bundle, df = get_bundle(), get_test()
cases = [str(c) for c in bundle["classes"]]
tab1, tab2, tab3 = st.tabs(["Live scenario", "Try it yourself", "About"])

with tab1:
    cs = st.columns([1, 1, 1, 1])
    picks = []
    for i, col in enumerate(cs[:3]):
        d = ["hypoxia", "dehydration", "spe_exposure"][i]
        picks.append(col.selectbox(f"Astronaut-{i + 1}", cases, index=cases.index(d) if d in cases else 0, key=f"p{i}"))
    speed = cs[3].select_slider("Speed", [0.5, 1, 2, 4], value=1)
    run = st.button("Run / replay scenario", type="primary")
    if run or not st.session_state.get("auto_done"):
        st.session_state["auto_done"] = True
        play(df, bundle, picks, speed)

with tab2:
    manual_tab(df, bundle)

with tab3:
    st.markdown("""
**What it does:** a proactive AI that watches five simulated data streams (suit vitals, urine chemistry,
habitat environment, radiation, face-camera fatigue metrics) and detects health and safety conditions.

**How:** machine-learning ensemble + hard safety rules + sensor-fault checks + trend-based early warning.
Each alert explains the likely cause and recommended action.

**Limits:** all data is simulated and generated with AI assistance. Thresholds and actions are placeholders
for real NASA standards. This is a research prototype, not a medical device.
""")