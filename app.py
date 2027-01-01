"""Flask REST API wrapping the astro_ai simulated astronaut health monitor."""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from astro_ai import ACTIONS, BASE, MODEL_FILE, Monitor, clean, load_data

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

SENSOR_FIELDS: tuple[str, ...] = (
    "activity",
    "hr",
    "spo2",
    "rr",
    "hrv",
    "skin_temp",
    "suit_o2_pct",
    "suit_co2_mmhg",
    "ph",
    "oxalate_mg_l",
    "volume_ml",
    "specific_gravity",
    "co2_mmhg",
    "o2_pct",
    "pressure_kpa",
    "temp_c",
    "humidity_pct",
    "dose_rate_usv_h",
    "cumulative_msv",
    "spe",
    "shield_zone",
    "ear",
    "blink_per_min",
    "yawns_per_min",
    "head_tilt_deg",
    "drowsy",
)

VITAL_FIELDS: tuple[str, ...] = (
    "hr",
    "spo2",
    "rr",
    "hrv",
    "skin_temp",
    "suit_o2_pct",
    "suit_co2_mmhg",
    "co2_mmhg",
    "o2_pct",
    "pressure_kpa",
    "temp_c",
    "humidity_pct",
    "dose_rate_usv_h",
    "cumulative_msv",
    "ear",
    "blink_per_min",
    "yawns_per_min",
    "head_tilt_deg",
    "activity",
)

SLOPE_FIELDS: dict[str, str] = {
    "hr_slope": "hr",
    "spo2_slope": "spo2",
    "hrv_slope": "hrv",
    "co2_slope": "co2_mmhg",
    "cumulative_msv_slope": "cumulative_msv",
}

SIM_VITALS_FIELDS: tuple[str, ...] = ("hr", "spo2", "rr", "hrv", "skin_temp")
SIM_CREW: dict[str, str] = {
    "Astronaut-1": "hypoxia",
    "Astronaut-2": "dehydration",
    "Astronaut-3": "spe_exposure",
}

SLOPE_WINDOW_MAXLEN = 60
HISTORY_MAXLEN = 120
ALERTS_MAXLEN = 100
START_TIME = time.monotonic()

# ---------------------------------------------------------------------------
# Engine & Shared Thread-Safe State
# ---------------------------------------------------------------------------

app = Flask(__name__)
_DEFAULT_CORS = "http://localhost:8501,http://127.0.0.1:8501,http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ASTRO_CORS_ORIGINS", _DEFAULT_CORS).split(",") if o.strip()]
CORS(app, resources={r"/*": {"origins": _ALLOWED_ORIGINS}})

state_lock = threading.Lock()
engine_bundle: dict[str, Any] | None = None
monitor: Monitor | None = None

slope_windows: dict[str, dict[str, deque[float]]] = {}
astronaut_ticks: dict[str, int] = {}
astronauts_state: dict[str, dict[str, Any]] = {}
prev_alert_state: dict[str, dict[str, Any]] = {}
alerts_log: deque[dict[str, Any]] = deque(maxlen=ALERTS_MAXLEN)


def init_engine() -> None:
    """Load the trained model bundle once and initialize the shared Monitor."""
    global engine_bundle, monitor

    model_path = MODEL_FILE
    if not os.path.isfile(model_path):
        fallback_path = os.path.join(BASE_DIR, MODEL_FILE)
        if os.path.isfile(fallback_path):
            model_path = fallback_path
        else:
            print(
                f"Error: Model file '{MODEL_FILE}' not found. "
                'Please run "python astro_ai.py train" first.',
                file=sys.stderr,
            )
            sys.exit(1)

    engine_bundle = joblib.load(model_path)
    monitor = Monitor(engine_bundle)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _to_plain_json(value: Any) -> Any:
    """Recursively convert NumPy/pandas scalars and containers to JSON-safe Python types."""
    if isinstance(value, dict):
        return {str(k): _to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_to_plain_json(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        num = float(value)
        return None if not math.isfinite(num) else num
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def _parse_finite_float(val: Any, field_name: str) -> float:
    """Parse a value into a finite float or raise ValueError."""
    if isinstance(val, bool):
        return float(int(val))
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{field_name}' must be numeric.") from exc
    if not math.isfinite(num):
        raise ValueError(f"Field '{field_name}' must be a finite number.")
    return num


def _validate_predict_item(payload: Any, index: int | None = None) -> tuple[str, float, dict[str, Any]]:
    """Validate a single /predict request payload and return (astronaut, minutes_per_tick, readings)."""
    prefix = f"Item {index}: " if index is not None else ""
    if not isinstance(payload, dict):
        raise ValueError(f"{prefix}Request body must be a JSON object.")

    raw_astro = payload.get("astronaut")
    if not isinstance(raw_astro, str) or not raw_astro.strip():
        raise ValueError(f"{prefix}'astronaut' must be a non-empty string.")
    astronaut = raw_astro.strip()

    raw_mpt = payload.get("minutes_per_tick", 1.0)
    if raw_mpt is None:
        minutes_per_tick = 1.0
    else:
        minutes_per_tick = _parse_finite_float(raw_mpt, f"{prefix}minutes_per_tick")
        if minutes_per_tick <= 0:
            raise ValueError(f"{prefix}'minutes_per_tick' must be greater than 0.")

    readings = payload.get("readings")
    if not isinstance(readings, dict):
        raise ValueError(f"{prefix}'readings' must be a JSON object.")

    if "activity" in readings and readings["activity"] is not None:
        if not isinstance(readings["activity"], str) or not readings["activity"].strip():
            raise ValueError(f"{prefix}'readings.activity' must be a non-empty string.")

    numeric_fields = [f for f in SENSOR_FIELDS if f != "activity"] + list(SLOPE_FIELDS.keys())
    for field in numeric_fields:
        if field in readings and readings[field] is not None:
            _parse_finite_float(readings[field], f"{prefix}readings.{field}")

    return astronaut, minutes_per_tick, readings


def _compute_slope(window: deque[float], n_points: int, minutes_per_tick: float) -> float:
    """Compute linear slope per 10 minutes over the most recent window points."""
    if len(window) < 3:
        return 0.0
    recent = list(window)[-n_points:]
    if len(recent) < 3:
        return 0.0
    x = np.arange(len(recent), dtype=float)
    y = np.asarray(recent, dtype=float)
    slope_per_tick = float(np.polyfit(x, y, 1)[0])
    slope_per_10min = slope_per_tick * 10.0 / minutes_per_tick
    return 0.0 if not math.isfinite(slope_per_10min) else slope_per_10min


def _extract_vitals(readings: dict[str, Any]) -> dict[str, Any]:
    """Extract the plain-typed vitals dictionary from incoming readings."""
    vitals: dict[str, Any] = {}
    for field in VITAL_FIELDS:
        val = readings.get(field)
        if val is None:
            vitals[field] = None
        elif field == "activity":
            vitals[field] = str(val)
        else:
            vitals[field] = _parse_finite_float(val, f"readings.{field}")
    return vitals


def _record_alerts(astronaut: str, enriched: dict[str, Any]) -> None:
    """Append deduplicated alert events for status transitions, early warnings, and sensor faults."""
    prev = prev_alert_state.get(astronaut)
    prev_status: str | None = prev["status"] if prev is not None else None
    prev_early_warning: bool = prev["early_warning"] if prev is not None else False
    prev_faults: set[str] = prev["sensor_faults"] if prev is not None else set()

    curr_status = str(enriched.get("status", "ok"))
    curr_early_warning = bool(enriched.get("early_warning", False))
    curr_faults = {str(f) for f in (enriched.get("sensor_faults") or [])}

    base_alert = {
        "tick": enriched["tick"],
        "time": enriched["time"],
        "astronaut": astronaut,
        "status": curr_status,
        "case": str(enriched.get("case", "")),
        "confidence": float(enriched.get("confidence", 0.0)),
        "message": str(enriched.get("message", "")),
        "action": str(enriched.get("action", "")),
    }

    if curr_status != "ok" and curr_status != prev_status:
        alerts_log.appendleft({**base_alert, "kind": "status_change"})
    elif curr_status == "ok" and prev_status is not None and prev_status != "ok":
        alerts_log.appendleft({**base_alert, "kind": "recovered"})

    if not prev_early_warning and curr_early_warning:
        alerts_log.appendleft({**base_alert, "kind": "early_warning"})

    new_faults = sorted(curr_faults - prev_faults)
    if new_faults:
        fault_text = f"Sensor fault detected: {', '.join(new_faults)}"
        msg = f"{base_alert['message']} ({fault_text})" if base_alert["message"] else fault_text
        alerts_log.appendleft({**base_alert, "message": msg, "kind": "sensor_fault"})

    prev_alert_state[astronaut] = {
        "status": curr_status,
        "early_warning": curr_early_warning,
        "sensor_faults": curr_faults,
    }


def _process_single_prediction(
    astronaut: str, minutes_per_tick: float, readings: dict[str, Any]
) -> dict[str, Any]:
    """Run slope calculation, Monitor inference, state update, and alert recording under lock."""
    if monitor is None:
        raise RuntimeError("Monitor engine is not initialized.")

    missing_fields = [f for f in SENSOR_FIELDS if f not in readings or readings[f] is None]
    vitals = _extract_vitals(readings)

    prepared_readings: dict[str, Any] = {}
    for k, v in readings.items():
        if v is None:
            prepared_readings[k] = None
        elif k == "activity":
            prepared_readings[k] = str(v)
        else:
            prepared_readings[k] = _parse_finite_float(v, f"readings.{k}")

    n_points = max(3, int(30 / minutes_per_tick))

    with state_lock:
        astro_windows = slope_windows.setdefault(
            astronaut,
            {metric: deque(maxlen=SLOPE_WINDOW_MAXLEN) for metric in SLOPE_FIELDS.values()},
        )
        for metric, window in astro_windows.items():
            val = prepared_readings.get(metric)
            if val is not None:
                window.append(float(val))

        for slope_field, metric in SLOPE_FIELDS.items():
            if prepared_readings.get(slope_field) is None:
                prepared_readings[slope_field] = _compute_slope(
                    astro_windows[metric], n_points, minutes_per_tick
                )

        raw_result = monitor.step(astronaut, prepared_readings)
        result = _to_plain_json(raw_result)

        tick = astronaut_ticks.get(astronaut, 0) + 1
        astronaut_ticks[astronaut] = tick
        now_iso = _utc_now_iso()

        enriched: dict[str, Any] = {
            **result,
            "tick": tick,
            "time": now_iso,
            "vitals": vitals,
            "missing_fields": missing_fields,
        }

        astro_entry = astronauts_state.setdefault(
            astronaut,
            {"latest": None, "history": deque(maxlen=HISTORY_MAXLEN)},
        )
        astro_entry["latest"] = enriched
        astro_entry["history"].append(
            {
                "tick": tick,
                "time": now_iso,
                "status": enriched.get("status", "ok"),
                "case": enriched.get("case", ""),
                "confidence": float(enriched.get("confidence", 0.0)),
                "vitals": vitals,
            }
        )

        _record_alerts(astronaut, enriched)
        return enriched


def _load_simulation_dataframe() -> pd.DataFrame:
    """Load and clean test.csv for simulation mode."""
    csv_path = "test.csv"
    if not os.path.isfile(csv_path):
        local_csv = os.path.join(BASE_DIR, "test.csv")
        if os.path.isfile(local_csv):
            csv_path = local_csv
    return clean(load_data(csv_path))


# ---------------------------------------------------------------------------
# Route Handlers
# ---------------------------------------------------------------------------


@app.get("/")
def serve_index() -> Response:
    """Serve frontend/index.html or return a plain fallback message if missing."""
    index_path = os.path.join(FRONTEND_DIR, "grus_dashboard.html")
    if os.path.isfile(index_path):
        return send_from_directory(FRONTEND_DIR, "grus_dashboard.html")
    return Response(
        "Dashboard not found (frontend/grus_dashboard.html missing). API is running.",
        status=200,
        mimetype="text/plain",
    )


@app.get("/health")
def get_health() -> tuple[Response, int]:
    """Return service health, loaded model classes, and uptime."""
    try:
        if engine_bundle is None:
            raise RuntimeError("Model bundle is not loaded.")
        classes = [str(c) for c in engine_bundle.get("classes", [])]
        return (
            jsonify(
                {
                    "status": "ok",
                    "cases": classes,
                    "model_file": MODEL_FILE,
                    "uptime_s": round(time.monotonic() - START_TIME, 2),
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/cases")
def get_cases() -> tuple[Response, int]:
    """Return mapping of supported health cases to recommended actions."""
    try:
        return jsonify({str(k): str(v) for k, v in ACTIONS.items()}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/predict")
def post_predict() -> tuple[Response, int]:
    """Process one sensor reading tick for a single astronaut."""
    try:
        payload = request.get_json(silent=True)
        astronaut, minutes_per_tick, readings = _validate_predict_item(payload)
        enriched = _process_single_prediction(astronaut, minutes_per_tick, readings)
        return jsonify(enriched), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/predict_batch")
def post_predict_batch() -> tuple[Response, int]:
    """Process a list of prediction payloads in order."""
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, list):
            raise ValueError("Request body must be a JSON array of prediction objects.")

        validated = [_validate_predict_item(item, index=i) for i, item in enumerate(payload)]
        results = [
            _process_single_prediction(astronaut, mpt, readings)
            for astronaut, mpt, readings in validated
        ]
        return jsonify(results), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/state")
def get_state() -> tuple[Response, int]:
    """Return the live dashboard state snapshot including astronaut history and alerts."""
    try:
        with state_lock:
            astronauts_snapshot = {
                name: {
                    "latest": entry["latest"],
                    "history": list(entry["history"]),
                }
                for name, entry in astronauts_state.items()
            }
            alerts_snapshot = list(alerts_log)

        return (
            jsonify(
                {
                    "server_time": _utc_now_iso(),
                    "astronauts": astronauts_snapshot,
                    "alerts": alerts_snapshot,
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/reset")
def post_reset() -> tuple[Response, int]:
    """Clear Monitor history, rolling slope windows, astronaut state, and alerts."""
    try:
        with state_lock:
            if monitor is not None:
                monitor.hist.clear()
            slope_windows.clear()
            astronaut_ticks.clear()
            astronauts_state.clear()
            prev_alert_state.clear()
            alerts_log.clear()
        return jsonify({"status": "cleared"}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/simulate")
def get_simulate() -> tuple[Response, int]:
    """Run an isolated precomputed 18-tick demo timeline from test.csv without mutating live state."""
    try:
        if engine_bundle is None:
            raise RuntimeError("Model bundle is not loaded.")

        df = _load_simulation_dataframe()
        nominal_df = df[df["case"] == "nominal"]
        if nominal_df.empty:
            raise RuntimeError("No 'nominal' rows found in test.csv.")

        timelines: dict[str, pd.DataFrame] = {}
        for astronaut_id, case_name in SIM_CREW.items():
            case_df = df[df["case"] == case_name].sort_values("severity")
            if case_df.empty:
                raise RuntimeError(f"No '{case_name}' rows found in test.csv.")

            nominal_rows = nominal_df.sample(n=6, replace=len(nominal_df) < 6)
            indices = np.linspace(0, len(case_df) - 1, 12, dtype=int)
            case_rows = case_df.iloc[indices]
            timelines[astronaut_id] = pd.concat([nominal_rows, case_rows], ignore_index=True)

        sim_monitor = Monitor(engine_bundle)
        total_ticks = 18
        ticks_output: list[dict[str, Any]] = []

        with state_lock:
            for tick_idx in range(total_ticks):
                tick_astronauts: list[dict[str, Any]] = []
                for astronaut_id in SIM_CREW:
                    row = timelines[astronaut_id].iloc[tick_idx]
                    readings = {
                        col: _to_plain_json(row[col])
                        for col in BASE
                        if col in row.index
                    }
                    result = _to_plain_json(sim_monitor.step(astronaut_id, readings))
                    sim_vitals = {
                        field: float(readings[field])
                        for field in SIM_VITALS_FIELDS
                        if field in readings and readings[field] is not None
                    }
                    tick_astronauts.append({**result, "vitals": sim_vitals})

                ticks_output.append({"tick": tick_idx, "astronauts": tick_astronauts})

        return (
            jsonify(
                {
                    "crew": SIM_CREW,
                    "problem_starts_at_tick": 6,
                    "ticks": ticks_output,
                }
            ),
            200,
        )
    except FileNotFoundError:
        return jsonify({"error": "Simulation dataset 'test.csv' not found."}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.errorhandler(404)
def handle_not_found(err: Exception) -> tuple[Response, int]:
    """Return JSON on unknown routes."""
    return jsonify({"error": str(err)}), 404


@app.errorhandler(405)
def handle_method_not_allowed(err: Exception) -> tuple[Response, int]:
    """Return JSON on unsupported HTTP methods."""
    return jsonify({"error": str(err)}), 405


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, load the ML model, and launch the Flask server."""
    parser = argparse.ArgumentParser(description="Astronaut Health Monitor REST API")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on (default: 5000)")
    args = parser.parse_args()

    init_engine()
    print(f"Astronaut Health Monitor API running at http://127.0.0.1:{args.port} (0.0.0.0:{args.port})")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()