#!/usr/bin/env python3
"""
ASTRO-AI: astronaut health monitor (SIMULATED PROJECT, not clinical)

  python astro_ai.py watch              auto-retrain whenever case01.csv is saved
  python astro_ai.py train              one full training run with detailed report
  python astro_ai.py demo hypoxia       simulate an astronaut drifting into a case
  python astro_ai.py predict file.csv   run the alert engine on a CSV of readings
"""
import argparse, io, os, sys, time, warnings
from collections import defaultdict, deque

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              IsolationForest, RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
DATA_FILE, MODEL_FILE, LOG_FILE = "case01.csv", "health_model.joblib", "training_log.csv"
MIN_ROWS = 20          # a case needs this many rows before it is trained on

EXPECTED_CASES = [
    "nominal", "resting_tachycardia", "cv_deconditioning", "irregular_rhythm", "hypoxia",
    "hypercapnia", "suit_scrubber_failure", "cabin_pressure_loss", "heat_stress", "cold_stress",
    "dehydration", "kidney_stone_risk", "acute_fatigue", "chronic_sleep_deprivation",
    "psychological_stress", "space_motion_sickness", "spe_exposure", "cumulative_dose_limit",
    "poor_shielding", "overexertion", "sedentary_deconditioning"]

SLOPES = ["hr_slope", "spo2_slope", "hrv_slope", "co2_slope", "cumulative_msv_slope"]
BASE = ["activity", "hr", "spo2", "rr", "hrv", "skin_temp", "suit_o2_pct", "suit_co2_mmhg",
        "ph", "oxalate_mg_l", "volume_ml", "specific_gravity",
        "co2_mmhg", "o2_pct", "pressure_kpa", "temp_c", "humidity_pct",
        "dose_rate_usv_h", "cumulative_msv", "spe", "shield_zone",
        "ear", "blink_per_min", "yawns_per_min", "head_tilt_deg", "drowsy"] + SLOPES
META = {"case", "stage", "severity", "_grp"}
ACT_MAP = {"rest": 0, "low": 1, "moderate": 2, "high": 3}
EXP_HR, EXP_RR, EXP_HRV = np.array([62, 75, 100, 130]), np.array([14, 17, 22, 27]), np.array([60, 52, 44, 36])

BOUNDS = {"hr": (20, 250), "spo2": (50, 100), "rr": (2, 80), "hrv": (0, 300), "skin_temp": (20, 45),
          "suit_o2_pct": (0, 100), "suit_co2_mmhg": (0, 60), "ph": (3, 10), "oxalate_mg_l": (0, 300),
          "volume_ml": (0, 2000), "specific_gravity": (1.0, 1.06), "co2_mmhg": (0, 60),
          "o2_pct": (0, 100), "pressure_kpa": (0, 120), "temp_c": (-20, 60), "humidity_pct": (0, 100),
          "dose_rate_usv_h": (0, 5000), "cumulative_msv": (0, 5000), "ear": (0, 0.6),
          "blink_per_min": (0, 80), "yawns_per_min": (0, 10), "head_tilt_deg": (-90, 90)}

# Hard safety rules. ALL THRESHOLDS ARE PLACEHOLDERS: replace with real standards.
RULES = [
    ("SpO2 critically low", "critical", lambda r: r["spo2"] < 90),
    ("SpO2 low", "warning", lambda r: 90 <= r["spo2"] < 94),
    ("Heart rate extreme", "critical", lambda r: r["hr"] > 185 or r["hr"] < 38),
    ("Resting tachycardia", "caution", lambda r: r["activity"] == 0 and r["hr"] > 110),
    ("Cabin CO2 critical", "critical", lambda r: r["co2_mmhg"] > 8),
    ("Cabin CO2 high", "warning", lambda r: 5 < r["co2_mmhg"] <= 8),
    ("Cabin O2 critical", "critical", lambda r: r["o2_pct"] < 19.0),
    ("Cabin O2 low", "warning", lambda r: 19.0 <= r["o2_pct"] < 19.5),
    ("Cabin pressure critical", "critical", lambda r: r["pressure_kpa"] < 80),
    ("Cabin pressure low", "warning", lambda r: 80 <= r["pressure_kpa"] < 95),
    ("Suit CO2 critical", "critical", lambda r: r["suit_co2_mmhg"] > 15),
    ("Suit CO2 high", "warning", lambda r: 10 < r["suit_co2_mmhg"] <= 15),
    ("Suit O2 low", "warning", lambda r: r["suit_o2_pct"] < 92),
    ("Solar storm, exposed zone", "critical", lambda r: r["spe"] >= 1 and r["shield_zone"] >= 2),
    ("Dose rate extreme", "critical", lambda r: r["dose_rate_usv_h"] > 300),
    ("Cumulative dose high", "warning", lambda r: r["cumulative_msv"] > 400),
    ("Hyperthermia", "warning", lambda r: r["skin_temp"] > 37.5),
]
ACTIONS = {
    "nominal": "No action.",
    "resting_tachycardia": "Rest, re-measure HR in 5 min; notify flight surgeon if persistent.",
    "cv_deconditioning": "Schedule cardiovascular exercise review; track resting HR/HRV trend.",
    "irregular_rhythm": "Request ECG review by flight surgeon; limit exertion.",
    "hypoxia": "Check suit/cabin O2 supply, stop exertion, verify SpO2 sensor.",
    "hypercapnia": "Check cabin CO2 scrubbers and ventilation; move to fresh-air zone.",
    "suit_scrubber_failure": "Switch to backup scrubber / return to airlock.",
    "cabin_pressure_loss": "Check hull/leak indicators; don suits; seal compartment.",
    "heat_stress": "Reduce activity, lower suit/cabin temperature, rehydrate.",
    "cold_stress": "Raise suit/cabin temperature; check insulation.",
    "dehydration": "Increase fluid intake; recheck urine specific gravity.",
    "kidney_stone_risk": "Increase fluids, review diet (oxalate); medical review.",
    "acute_fatigue": "Enforce rest period; reassign critical tasks.",
    "chronic_sleep_deprivation": "Review sleep schedule and workload; medical consult.",
    "psychological_stress": "Schedule private conference with support team; reduce workload.",
    "space_motion_sickness": "Limit head movement; follow vestibular protocol.",
    "spe_exposure": "Move to storm shelter immediately; log dose.",
    "cumulative_dose_limit": "Restrict EVA/exposed time; review dose budget.",
    "poor_shielding": "Relocate from low-shielding zone; inspect shielding.",
    "overexertion": "Stop activity, cool down, monitor recovery.",
    "sedentary_deconditioning": "Schedule exercise session.",
}
LEVELS = ["ok", "watch", "caution", "warning", "critical"]
MERGE = {"cv_deconditioning": "deconditioning", "sedentary_deconditioning": "deconditioning"}
EXPECTED_CASES = list(dict.fromkeys(MERGE.get(c, c) for c in EXPECTED_CASES))
ACTIONS["deconditioning"] = "Schedule exercise session; review resting HR/HRV trend."


class DataError(Exception):
    pass


# ------------------------------------------------------------------ data
def norm_case(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def load_data(path):
    if not os.path.exists(path):
        raise DataError(f"{path} not found (run from the folder that contains it)")
    for _ in range(5):                                   # file may be locked mid-save
        try:
            with open(path, encoding="utf-8-sig") as fh:
                lines = [l.strip() for l in fh if l.strip() and not l.strip().startswith("```") and "," in l]
            break
        except PermissionError:
            time.sleep(1)
    else:
        raise DataError("cannot read file (locked)")
    h = next((i for i, l in enumerate(lines) if l.lower().startswith("case,")), None)
    if h is None:
        raise DataError("header row starting with 'case,' not found")
    header = lines[h]
    body = [header] + [l for l in lines[h + 1:] if l.lower() != header.lower()]
    df = pd.read_csv(io.StringIO("\n".join(body)), on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def clean(df):
    need = [c for c in BASE if c not in SLOPES] + ["case"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {missing}")
    df = df[df["case"].notna()].copy()
    df["case"] = df["case"].map(norm_case)
    df["case"] = df["case"].replace(MERGE)
    df = df[df["case"] != "case"]
    raw = df["activity"].astype(str).str.strip().str.lower()
    df["activity"] = raw.map(ACT_MAP).fillna(pd.to_numeric(raw, errors="coerce"))
    for c in SLOPES:
        if c not in df.columns:
            df[c] = 0.0
    for c in BASE + (["severity"] if "severity" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df[BASE].isna().mean(axis=1) <= 0.3]
    df[BASE] = df[BASE].fillna(df[BASE].median())
    df["activity"] = df["activity"].round().clip(0, 3)
    df["shield_zone"] = df["shield_zone"].round().clip(0, 2)
    df["spe"] = (df["spe"] > 0.5).astype(int)
    df["drowsy"] = (df["drowsy"] > 0.5).astype(int)
    keep = BASE + ["case"] + [c for c in ("stage", "severity") if c in df.columns]
    return df[keep].drop_duplicates().reset_index(drop=True)


def assign_groups(df):
    """Consecutive rows of a case form blocks; whole blocks stay in train OR test."""
    grp = pd.Series(index=df.index, dtype=object)
    for case, idx in df.groupby("case").groups.items():
        size = int(np.clip(len(idx) // 4, 5, 30))
        grp.loc[idx] = [f"{case}_{i // size}" for i in range(len(idx))]
    return grp


def progress(df):
    counts = df["case"].value_counts()
    have = [c for c in EXPECTED_CASES if c in counts.index]
    todo = [c for c in EXPECTED_CASES if c not in counts.index]
    unknown = [c for c in counts.index if c not in EXPECTED_CASES]
    print(f"data: {len(df)} rows | {len(have)}/{len(EXPECTED_CASES)} cases collected"
          + (f" | next: {todo[0]}" if todo else " | ALL CASES PRESENT"))
    if unknown:
        print("  unexpected case names (typos?): " + ", ".join(unknown))
    return counts


def engineer(d):
    f = d.copy()
    a = f["activity"].round().clip(0, 3).astype(int).to_numpy()
    z = f["shield_zone"].round().clip(0, 2).astype(int).to_numpy()
    f["hr_dev"] = f["hr"] - EXP_HR[a]
    f["rr_dev"] = f["rr"] - EXP_RR[a]
    f["hrv_dev"] = f["hrv"] - EXP_HRV[a]
    f["hrv_ratio"] = f["hrv"] / EXP_HRV[a]
    f["spo2_per_rr"] = f["spo2"] / f["rr"].clip(lower=1)
    f["o2_deficit"] = 21 - f["o2_pct"]
    f["suit_o2_deficit"] = 99 - f["suit_o2_pct"]
    f["co2_excess"] = f["co2_mmhg"] - 3
    f["suit_co2_excess"] = f["suit_co2_mmhg"] - 3
    f["pressure_dev"] = 101.3 - f["pressure_kpa"]
    f["skin_dev"] = f["skin_temp"] - 33.5
    f["room_temp_dev"] = f["temp_c"] - 22
    f["heat_load"] = f["skin_dev"] + 0.3 * f["room_temp_dev"] + 0.05 * (f["humidity_pct"] - 45)
    f["hydration_stress"] = (f["specific_gravity"] - 1.015) * 100 + (200 - f["volume_ml"]) / 50
    f["stone_score"] = (f["oxalate_mg_l"] / 25) * (f["specific_gravity"] / 1.015) * (6.0 / f["ph"].clip(lower=1))
    f["log_dose_rate"] = np.log1p(f["dose_rate_usv_h"])
    f["effective_dose_rate"] = f["dose_rate_usv_h"] * np.array([0.2, 1.0, 1.5])[z]
    f["cum_dose_frac"] = f["cumulative_msv"] / 500
    f["fatigue_score"] = (0.30 - f["ear"]) * 20 + (f["blink_per_min"] - 15) / 3 + f["yawns_per_min"] * 2 + f["drowsy"]
    f["stress_score"] = f["hr_dev"] / 10 - f["hrv_dev"] / 15
    f["vestibular"] = f["head_tilt_deg"] - 5
    f["resp_load"] = f["rr_dev"] / 4 + f["co2_excess"] + f["suit_co2_excess"] / 3
    f["trend_mag"] = f[SLOPES].abs().sum(axis=1)
    return f


def build_ensemble(fast=True):
    s = 0.5 if fast else 1.0
    return VotingClassifier(
        [("hgb", HistGradientBoostingClassifier(max_iter=int(100 * s), learning_rate=0.1, max_depth=6,
                                                l2_regularization=1.0, random_state=SEED)),
         ("rf", RandomForestClassifier(n_estimators=int(300 * s), class_weight="balanced", n_jobs=-1, random_state=SEED)),
         ("et", ExtraTreesClassifier(n_estimators=int(400 * s), class_weight="balanced", n_jobs=-1, random_state=SEED)),
         ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=3000)))],
        voting="soft", weights=[2, 1, 1, 1])


# ------------------------------------------------------------------ training
def evaluate(X, y, groups, fast, verbose):
    classes = np.unique(y)
    n_splits = max(2, min(5, int(groups.groupby(y).nunique().min())))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    proba = cross_val_predict(build_ensemble(fast), X, y, cv=cv, groups=groups, method="predict_proba")
    pred = classes[proba.argmax(1)]
    acc, f1m = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    ll = log_loss(y, proba, labels=classes)
    missed = np.nan
    if "nominal" in classes:
        sick = (y != "nominal").to_numpy()
        missed = float(((pred == "nominal") & sick).sum() / max(sick.sum(), 1))
    print(f"blocked {n_splits}-fold CV: accuracy {acc:.3f} | macro-F1 {f1m:.3f} | log-loss {ll:.3f} "
          f"| missed-problem rate {missed:.1%}")
    f1s = pd.Series(f1_score(y, pred, average=None, labels=classes), index=classes).sort_values()
    print("weakest cases (F1): " + ", ".join(f"{k} {v:.2f}" for k, v in f1s.head(3).items()))
    cm = pd.crosstab(y, pred)
    cm.to_csv("confusion_matrix.csv")
    if verbose:
        print(classification_report(y, pred, digits=3))
        pairs = sorted([(int(cm.loc[t, p]), t, p) for t in cm.index for p in cm.columns
                        if t != p and cm.loc[t, p] > 0], reverse=True)[:10]
        print("most confused (count, true -> predicted):")
        for n, t, p in pairs:
            print(f"  {n:3d}  {t} -> {p}")
    return {"cv_accuracy": round(acc, 4), "cv_macro_f1": round(f1m, 4), "missed_rate": round(missed, 4)}


def train_once(path, fast=True, do_cv=True, verbose=False):
    t0 = time.time()
    df = clean(load_data(path))
    counts = progress(df)
    small = counts[counts < MIN_ROWS]
    if len(small):
        print(f"  waiting for more rows (<{MIN_ROWS}): " + ", ".join(f"{k}({v})" for k, v in small.items()))
        df = df[~df["case"].isin(small.index)].reset_index(drop=True)
    if df["case"].nunique() < 2:
        raise DataError(f"need at least 2 cases with {MIN_ROWS}+ rows")
    df["_grp"] = assign_groups(df)
    fe = engineer(df)
    feats = [c for c in fe.columns if c not in META]
    X, y, groups = fe[feats], fe["case"], fe["_grp"]
    classes = np.unique(y)

    metrics = evaluate(X, y, groups, fast, verbose) if do_cv else {}

    ens = build_ensemble(fast)
    final = CalibratedClassifierCV(ens, method="sigmoid", cv=3) if y.value_counts().min() >= 9 else ens
    final.fit(X, y)

    nom = X[y == "nominal"] if "nominal" in classes else X
    scaler = StandardScaler().fit(nom)
    iso = IsolationForest(n_estimators=200, random_state=SEED).fit(scaler.transform(nom))
    thr = float(np.percentile(iso.score_samples(scaler.transform(nom)), 1))

    if verbose:
        rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(X, y)
        print("top features:\n" + pd.Series(rf.feature_importances_, feats).nlargest(12).round(3).to_string())

    bundle = {"model": final, "feats": feats, "classes": final.classes_, "iso": iso, "scaler": scaler,
              "thr": thr, "med": df[BASE].median(), "nom_mean": nom.mean(), "nom_std": nom.std().clip(lower=1e-6)}
    tmp = MODEL_FILE + ".tmp"
    joblib.dump(bundle, tmp)
    os.replace(tmp, MODEL_FILE)                          # atomic: monitors never see a half-written model

    secs = round(time.time() - t0, 1)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": len(df), "cases": len(classes), "seconds": secs, **metrics}
    pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
    print(f"saved {MODEL_FILE} ({len(df)} rows, {len(classes)} cases, {secs}s)")
    return bundle


def watch(args):
    print(f"watching {args.file}: save it (Ctrl+S) after each paste and the model retrains. Ctrl+C to stop.")
    last = None
    try:
        while True:
            try:
                st = os.stat(args.file)
                sig = (st.st_mtime, st.st_size)
            except FileNotFoundError:
                print("waiting for file ...")
                time.sleep(args.interval)
                continue
            if sig != last:
                time.sleep(2)                            # let the save finish
                st2 = os.stat(args.file)
                if (st2.st_mtime, st2.st_size) != sig:
                    continue
                last = sig
                print(f"\n[{time.strftime('%H:%M:%S')}] change detected -> retraining")
                try:
                    train_once(args.file, fast=True, do_cv=not args.no_cv)
                except DataError as e:
                    print("data problem:", e)
                except Exception as e:
                    print("training failed:", repr(e))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped.")


# ------------------------------------------------------------------ monitor
class Monitor:
    """Per-astronaut proactive monitor. Reloads the model automatically when it is retrained."""

    def __init__(self, bundle=None, persist=2):
        self.persist = persist
        self.hist = defaultdict(lambda: deque(maxlen=12))
        self._mtime = None
        self._load(bundle)

    def _load(self, bundle=None):
        if bundle is None:
            bundle = joblib.load(MODEL_FILE)
            self._mtime = os.path.getmtime(MODEL_FILE)
        self.__dict__.update(bundle)

    def _maybe_reload(self):
        try:
            if self._mtime is not None and os.path.getmtime(MODEL_FILE) != self._mtime:
                self._load()
        except Exception:
            pass

    def step(self, aid, raw):
        self._maybe_reload()
        row, faults = dict(raw), []
        if isinstance(row.get("activity"), str):
            row["activity"] = ACT_MAP.get(row["activity"].strip().lower(), np.nan)
        for c in BASE:
            try:
                v = float(row.get(c, np.nan))
            except (TypeError, ValueError):
                v = np.nan
            lo, hi = BOUNDS.get(c, (-np.inf, np.inf))
            if not np.isfinite(v) or not lo <= v <= hi:
                if c in BOUNDS or c == "activity":
                    faults.append(c)
                v = float(self.med[c])
            row[c] = v

        rule_alerts, lvl = [], 0
        for name, sev, fn in RULES:
            if fn(row):
                rule_alerts.append(f"{sev.upper()}: {name}")
                lvl = max(lvl, LEVELS.index(sev))

        X1 = engineer(pd.DataFrame([row]))[self.feats]
        p = self.model.predict_proba(X1)[0]
        order = np.argsort(p)[::-1]
        top = [(str(self.classes[i]), float(p[i])) for i in order[:3]]
        case, conf = top[0]
        cl = list(self.classes)
        p_nom = float(p[cl.index("nominal")]) if "nominal" in cl else 0.0
        anomalous = bool(self.iso.score_samples(self.scaler.transform(X1))[0] < self.thr)

        h = self.hist[aid]
        h.append({"case": case, "p_nom": p_nom, "hr": row["hr"], "spo2": row["spo2"], "rr": row["rr"]})
        if len(h) >= 6:
            for k in ("hr", "spo2", "rr"):
                if len({x[k] for x in list(h)[-6:]}) == 1:
                    faults.append(f"{k} flatline")

        notes, early = [], False
        if case != "nominal":
            base = 3 if conf >= 0.75 else 2 if conf >= 0.5 else 1
            recent = [x["case"] for x in list(h)[-self.persist:]]
            persistent = len(recent) >= self.persist and all(c == case for c in recent)
            lvl = max(lvl, base if persistent else min(base, 1))
            if not persistent:
                notes.append("not yet persistent")
        elif anomalous:
            lvl = max(lvl, 2)
            notes.append("reading matches no known case (anomaly)")
        pn = [x["p_nom"] for x in list(h)[-4:]]
        if len(pn) == 4 and all(pn[i] > pn[i + 1] for i in range(3)) and pn[0] - pn[-1] >= 0.15 and pn[-1] >= 0.4:
            early, lvl = True, max(lvl, 1)
            notes.append("EARLY WARNING: normal-probability falling steadily")

        z = ((X1.iloc[0] - self.nom_mean) / self.nom_std).sort_values(key=abs, ascending=False)
        reasons = [f"{k} {'high' if v > 0 else 'low'} (z={v:+.1f})" for k, v in z.head(4).items()] \
            if case != "nominal" else []
        status = LEVELS[lvl]
        action = ACTIONS.get(case, "Notify flight surgeon.") if status != "ok" else ACTIONS["nominal"]
        msg = " | ".join(filter(None, [
            ", ".join(rule_alerts), ", ".join(notes),
            ("why: " + "; ".join(reasons)) if reasons else "",
            ("sensor check: " + ", ".join(sorted(set(faults)))) if faults else "",
            f"action: {action}" if status != "ok" else ""])) or "all clear"
        return {"astronaut": aid, "status": status, "case": case, "confidence": conf,
                "differential": top, "reasons": reasons, "rule_alerts": rule_alerts,
                "sensor_faults": sorted(set(faults)), "anomaly": anomalous,
                "early_warning": early, "action": action, "message": msg}


def demo(args):
    df = clean(load_data(args.file))
    if args.case not in set(df["case"]):
        raise DataError(f"case '{args.case}' not in data yet. Available: {sorted(set(df['case']))}")
    sub = df[df["case"] == args.case]
    if "severity" in sub.columns:
        sub = sub.sort_values("severity")
    sub = sub.iloc[np.linspace(0, len(sub) - 1, 8).astype(int)]
    if "nominal" in set(df["case"]):
        sub = pd.concat([df[df["case"] == "nominal"].sample(4, random_state=1), sub])
    mon = Monitor()
    print(f"demo: astronaut drifts into '{args.case}' (rows come from training data, so confidence is optimistic)")
    for t, (_, r) in enumerate(sub.iterrows()):
        o = mon.step("A1", r[BASE].to_dict())
        print(f"t={t:02d} [{o['status'].upper():8}] {o['case']} ({o['confidence']:.0%}) | {o['message']}")


def predict_file(args):
    mon, df, out = Monitor(), pd.read_csv(args.csv), []
    for _, r in df.iterrows():
        o = mon.step(r.get("astronaut", "A1"), r.to_dict())
        out.append({"astronaut": o["astronaut"], "status": o["status"], "case": o["case"],
                    "confidence": round(o["confidence"], 3), "message": o["message"]})
    res = pd.DataFrame(out)
    res.to_csv("alerts.csv", index=False)
    print(res["status"].value_counts().to_string())
    print("wrote alerts.csv")


def main():
    ap = argparse.ArgumentParser(description="ASTRO-AI astronaut health monitor (simulation)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("watch"); p.add_argument("--file", default=DATA_FILE)
    p.add_argument("--interval", type=float, default=3); p.add_argument("--no-cv", action="store_true")
    p = sub.add_parser("train"); p.add_argument("--file", default=DATA_FILE)
    p.add_argument("--fast", action="store_true"); p.add_argument("--no-cv", action="store_true")
    p = sub.add_parser("demo"); p.add_argument("case", nargs="?", default="hypoxia"); p.add_argument("--file", default=DATA_FILE)
    p = sub.add_parser("predict"); p.add_argument("csv")
    a = ap.parse_args()
    try:
        if a.cmd == "watch":
            watch(a)
        elif a.cmd == "train":
            train_once(a.file, fast=a.fast, do_cv=not a.no_cv, verbose=True)
        elif a.cmd == "demo":
            demo(a)
        else:
            predict_file(a)
    except DataError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()