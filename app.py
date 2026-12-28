"""
NASA Turbofan Engine Degradation – Advanced Flask Web App
=========================================================
Features
--------
- App-factory pattern with Flask Blueprints (api, ui)
- Rate limiting via Flask-Limiter
- Request timing middleware
- Structured JSON error handlers (400, 404, 429, 500)
- /api/health        – liveness probe
- /api/stats         – model + dataset statistics
- /api/predict       – single-engine prediction
- /api/batch_predict – multi-engine batch (JSON or CSV upload)
- /api/history       – last 50 predictions this session
- /api/fleet         – fleet-level risk summary from test_predictions.csv
- /                  – full dashboard UI with:
      • animated SVG gauge
      • Chart.js sensor trend, risk donut, RUL scatter
      • live prediction history table
      • fleet explorer with pagination + filtering
"""

from __future__ import annotations

import io
import logging
import time
import uuid
import warnings
from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from flask import (
    Blueprint, Flask, Response, jsonify, make_response,
    render_template_string, request, session, g
)
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# ══════════════════════════════════════════════════════════════════════════════
# Constants & model loading
# ══════════════════════════════════════════════════════════════════════════════
SENSORS  = [f"s{i}" for i in range(1, 22)]
COLS     = ["unit", "cycle", "op1", "op2", "op3"] + SENSORS
WINDOW   = 30
RISK_THRESHOLDS = {"Critical": 0.75, "High": 0.50, "Moderate": 0.25}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("turbofan")


@lru_cache(maxsize=1)
def load_model() -> dict:
    logger.info("Loading model bundle …")
    return joblib.load("engine_model.joblib")


@lru_cache(maxsize=1)
def load_test_df() -> pd.DataFrame:
    df = pd.read_csv("test_predictions.csv")
    df["risk_level"] = df["failure_probability"].apply(risk_label)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Feature engineering (mirrors notebook)
# ══════════════════════════════════════════════════════════════════════════════
def condition(d: pd.DataFrame) -> pd.Series:
    return (
        d.op1.round(0).astype(int).astype(str)
        + "_"
        + d.op2.round(1).astype(str)
        + "_"
        + d.op3.astype(int).astype(str)
    )


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    model  = load_model()
    stats  = model["stats"]
    feats  = model["features"]
    window = model["window"]

    k         = condition(d)
    mean_vals = stats["mean"].reindex(k).fillna(stats["mean"].mean())
    std_vals  = stats["std"].reindex(k).fillna(stats["std"].mean())
    z         = (d[SENSORS].values - mean_vals.values) / std_vals.values
    z         = pd.DataFrame(z, columns=SENSORS, index=d.index)

    gz  = z.groupby(d.engine, sort=False)
    out = [d[["cycle", "op1", "op2", "op3"]], z]
    for w in (10, window):
        r = gz.rolling(w, min_periods=1)
        out.append(r.mean().droplevel(0).sort_index().add_suffix(f"_mean{w}"))
        out.append(r.std().droplevel(0).sort_index().fillna(0).add_suffix(f"_std{w}"))
    base = gz.head(10).groupby(d.engine).mean()
    out.append((out[-2] - base.loc[d.engine].values).add_suffix("_drift"))
    return pd.concat(out, axis=1)[feats]


# ══════════════════════════════════════════════════════════════════════════════
# Prediction helpers
# ══════════════════════════════════════════════════════════════════════════════
def risk_label(prob: float) -> str:
    if prob >= RISK_THRESHOLDS["Critical"]: return "Critical"
    if prob >= RISK_THRESHOLDS["High"]:     return "High"
    if prob >= RISK_THRESHOLDS["Moderate"]: return "Moderate"
    return "Low"


def predict_engine(cycles_data: list[dict], engine_id: str = "submitted_1") -> dict:
    model = load_model()
    df    = pd.DataFrame(cycles_data, columns=COLS)
    df["engine"] = engine_id

    X    = make_features(df)
    last = X.iloc[[-1]]

    prob = float(model["classifier"].predict_proba(last)[0, 1])
    pred = int(model["classifier"].predict(last)[0])
    rul  = float(model["regressor"].predict(last)[0])

    # per-sensor z-scores for the last cycle (for trend chart)
    sensor_z = {
        s: round(float(X[s].iloc[-1]), 4) for s in SENSORS
    }

    return {
        "engine_id":              engine_id,
        "failure_probability":    round(prob, 4),
        "fails_within_30_cycles": bool(pred),
        "predicted_RUL":          round(max(rul, 0), 1),
        "risk_level":             risk_label(prob),
        "cycles_submitted":       len(cycles_data),
        "sensor_z_scores":        sensor_z,
        "timestamp":              datetime.now(timezone.utc).isoformat(),
    }


def validate_cycles(cycles: list[dict]) -> str | None:
    """Return error message or None."""
    if not cycles:
        return "No cycle data provided."
    required = set(COLS)
    for i, row in enumerate(cycles):
        missing = required - set(row.keys())
        if missing:
            return f"Row {i} is missing fields: {sorted(missing)}"
        for field in COLS:
            try:
                float(row[field])
            except (ValueError, TypeError):
                return f"Row {i} field '{field}' is not numeric."
    return None


# ══════════════════════════════════════════════════════════════════════════════
# In-memory prediction history (per-process, last 50)
# ══════════════════════════════════════════════════════════════════════════════
_history: deque[dict] = deque(maxlen=50)


# ══════════════════════════════════════════════════════════════════════════════
# Blueprints
# ══════════════════════════════════════════════════════════════════════════════
api_bp = Blueprint("api", __name__, url_prefix="/api")
ui_bp  = Blueprint("ui",  __name__)


# ── API: health ───────────────────────────────────────────────────────────────
@api_bp.route("/health")
def health():
    model = load_model()
    return jsonify({
        "status":          "ok",
        "model_type":      type(model["classifier"]).__name__,
        "sklearn_version": model.get("sklearn_version", "unknown"),
        "uptime_s":        round(time.time() - _start_time, 1),
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    })


# ── API: model + dataset stats ────────────────────────────────────────────────
@api_bp.route("/stats")
def stats():
    df  = load_test_df()
    rc  = df["risk_level"].value_counts().to_dict()
    mae = round(float((df["predicted_RUL"] - df["true_RUL"]).abs().mean()), 2)
    return jsonify({
        "total_test_engines":  len(df),
        "accuracy_pct":        round(float((df["fails_within_30"] == (df["failure_probability"] >= 0.5)).mean()) * 100, 2),
        "mean_abs_rul_error":  mae,
        "risk_distribution":   rc,
        "sensor_count":        len(SENSORS),
        "feature_count":       len(load_model()["features"]),
        "window_cycles":       load_model()["window"],
    })


# ── API: single predict ───────────────────────────────────────────────────────
@api_bp.route("/predict", methods=["POST"])
def predict():
    body   = request.get_json(force=True, silent=True) or {}
    cycles = body.get("cycles", [])
    err    = validate_cycles(cycles)
    if err:
        return jsonify({"error": err}), 400

    engine_id = body.get("engine_id") or f"user_{uuid.uuid4().hex[:6]}"
    result = predict_engine(cycles, engine_id)
    _history.appendleft({**result, "request_id": g.request_id})
    return jsonify(result)


# ── API: batch predict (JSON array of engines OR CSV upload) ──────────────────
@api_bp.route("/batch_predict", methods=["POST"])
def batch_predict():
    # ── CSV upload path ──
    if "file" in request.files:
        f = request.files["file"]
        try:
            raw = pd.read_csv(io.StringIO(f.read().decode()))
        except Exception as e:
            return jsonify({"error": f"CSV parse error: {e}"}), 400

        required_cols = set(COLS)
        missing = required_cols - set(raw.columns)
        if missing:
            return jsonify({"error": f"CSV missing columns: {sorted(missing)}"}), 400

        # group by unit → one prediction per unit
        results = []
        for unit_id, grp in raw.groupby("unit"):
            cycles = grp[COLS].to_dict(orient="records")
            engine_id = f"upload_unit_{unit_id}"
            try:
                res = predict_engine(cycles, engine_id)
                results.append(res)
            except Exception as e:
                results.append({"engine_id": engine_id, "error": str(e)})
        return jsonify({"count": len(results), "results": results})

    # ── JSON path ──
    body    = request.get_json(force=True, silent=True) or {}
    engines = body.get("engines", [])
    if not engines or not isinstance(engines, list):
        return jsonify({"error": "Provide 'engines' as a list of {engine_id, cycles} objects."}), 400

    results = []
    for item in engines[:20]:          # cap at 20 engines per request
        eid    = item.get("engine_id", f"user_{uuid.uuid4().hex[:6]}")
        cycles = item.get("cycles", [])
        err    = validate_cycles(cycles)
        if err:
            results.append({"engine_id": eid, "error": err})
        else:
            try:
                results.append(predict_engine(cycles, eid))
            except Exception as e:
                results.append({"engine_id": eid, "error": str(e)})

    return jsonify({"count": len(results), "results": results})


# ── API: prediction history ───────────────────────────────────────────────────
@api_bp.route("/history")
def history():
    return jsonify({"count": len(_history), "predictions": list(_history)})


# ── API: fleet summary ────────────────────────────────────────────────────────
@api_bp.route("/fleet")
def fleet():
    df    = load_test_df()
    page  = max(int(request.args.get("page",  1)), 1)
    limit = min(int(request.args.get("limit", 50)), 200)
    risk  = request.args.get("risk", "").strip()
    q     = request.args.get("q",    "").strip().lower()

    sub = df
    if risk:
        sub = sub[sub["risk_level"] == risk]
    if q:
        sub = sub[sub["engine"].str.lower().str.contains(q)]

    total  = len(sub)
    offset = (page - 1) * limit
    page_df = sub.iloc[offset: offset + limit]

    return jsonify({
        "total":   total,
        "page":    page,
        "limit":   limit,
        "pages":   max(1, -(-total // limit)),
        "results": page_df.to_dict(orient="records"),
    })


# ── UI ─────────────────────────────────────────────────────────────────────────
@ui_bp.route("/")
def index():
    return render_template_string(HTML)


# ══════════════════════════════════════════════════════════════════════════════
# App factory
# ══════════════════════════════════════════════════════════════════════════════
def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = "turbofan-dev-secret"

    # ── rate limiter ──
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=["200 per minute"],
        storage_uri="memory://",
    )
    limiter.limit("30 per minute")(predict)
    limiter.limit("10 per minute")(batch_predict)

    # ── request timing middleware ──
    @app.before_request
    def _before():
        g.start      = time.perf_counter()
        g.request_id = uuid.uuid4().hex[:8]

    @app.after_request
    def _after(resp: Response) -> Response:
        elapsed = round((time.perf_counter() - g.start) * 1000, 2)
        resp.headers["X-Request-ID"]   = g.request_id
        resp.headers["X-Response-Time"] = f"{elapsed}ms"
        logger.info(
            "%s %s → %s  [%sms] id=%s",
            request.method, request.path,
            resp.status_code, elapsed, g.request_id,
        )
        return resp

    # ── structured JSON error handlers ──
    @app.errorhandler(400)
    def bad_request(e):
        return jsonify({"error": "Bad request", "detail": str(e)}), 400

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not found", "path": request.path}), 404

    @app.errorhandler(429)
    def rate_limited(e):
        return jsonify({"error": "Rate limit exceeded. Slow down."}), 429

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error", "detail": str(e)}), 500

    app.register_blueprint(api_bp)
    app.register_blueprint(ui_bp)
    return app


# ══════════════════════════════════════════════════════════════════════════════
# HTML  (single-file UI – dark aerospace theme)
# ══════════════════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Turbofan Engine Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
/* ── base ── */
:root{
  --bg:#060a0f;--surface:#0d1117;--card:#111820;--border:#1e2b3a;
  --accent:#00bfff;--accent2:#7c3aed;--ok:#22c55e;--warn:#f59e0b;
  --danger:#ef4444;--text:#cdd9e5;--muted:#637089;--dim:#1a2535;
  --font:'Inter',system-ui,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--font);min-height:100vh}
a{color:var(--accent);text-decoration:none}

/* ── layout ── */
.app-wrap{display:flex;min-height:100vh}
.sidebar{width:220px;min-width:220px;background:var(--surface);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:1.25rem .75rem;gap:.25rem;position:sticky;top:0;height:100vh}
.sidebar .logo{display:flex;align-items:center;gap:.6rem;padding:.5rem .5rem 1.25rem;border-bottom:1px solid var(--border);margin-bottom:.5rem}
.sidebar .logo svg{flex-shrink:0}
.sidebar .logo span{font-size:.95rem;font-weight:700;color:var(--accent);line-height:1.2}
.nav-item{display:flex;align-items:center;gap:.6rem;padding:.55rem .75rem;border-radius:7px;cursor:pointer;font-size:.88rem;color:var(--muted);transition:background .15s,color .15s;border:none;background:transparent;width:100%;text-align:left}
.nav-item:hover{background:var(--dim);color:var(--text)}
.nav-item.active{background:linear-gradient(90deg,rgba(0,191,255,.15),transparent);color:var(--accent);font-weight:600}
.nav-item svg{flex-shrink:0;opacity:.7}
.nav-item.active svg{opacity:1}
.main{flex:1;overflow:auto;display:flex;flex-direction:column}
header{background:var(--surface);border-bottom:1px solid var(--border);padding:.85rem 1.75rem;display:flex;align-items:center;justify-content:space-between}
header .title{font-size:.95rem;font-weight:600;color:var(--text)}
header .meta{font-size:.78rem;color:var(--muted);display:flex;gap:1rem;align-items:center}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.page{display:none;padding:1.5rem 1.75rem;flex:1}
.page.active{display:block}
.page-title{font-size:1.1rem;font-weight:700;color:var(--text);margin-bottom:1.25rem}

/* ── cards ── */
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1.25rem}
.card-title{font-size:.8rem;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:1rem}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
.grid-3{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
.grid-4{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}

/* ── stat cards ── */
.stat-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1.1rem 1.25rem}
.stat-val{font-size:2rem;font-weight:800;line-height:1}
.stat-lbl{font-size:.75rem;color:var(--muted);margin-top:.35rem}
.stat-sub{font-size:.72rem;margin-top:.5rem}

/* ── gauge ── */
.gauge-wrap{display:flex;flex-direction:column;align-items:center;gap:.75rem;padding:.5rem}
#gauge-svg{overflow:visible}
.gauge-pct{font-size:2.4rem;font-weight:800;fill:var(--text);font-family:var(--font)}
.gauge-lbl{font-size:.72rem;fill:var(--muted);font-family:var(--font)}

/* ── result metrics ── */
.result-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:.85rem;margin-top:1rem}
.r-metric{background:var(--dim);border:1px solid var(--border);border-radius:8px;padding:.9rem 1rem}
.r-val{font-size:1.6rem;font-weight:700}
.r-lbl{font-size:.75rem;color:var(--muted);margin-top:.2rem}

/* ── badges ── */
.badge{display:inline-flex;align-items:center;padding:.2rem .65rem;border-radius:4px;font-size:.78rem;font-weight:600;gap:.3rem}
.Low     {background:rgba(34,197,94,.12);color:var(--ok)}
.Moderate{background:rgba(245,158,11,.12);color:var(--warn)}
.High    {background:rgba(239,68,68,.12);color:#fb923c}
.Critical{background:rgba(239,68,68,.2);color:var(--danger)}

/* ── forms ── */
label{display:block;font-size:.8rem;color:var(--muted);margin-bottom:.3rem}
input,select,textarea{
  width:100%;background:var(--dim);border:1px solid var(--border);
  border-radius:6px;padding:.5rem .75rem;color:var(--text);font-size:.88rem;
  font-family:var(--font);transition:border-color .15s
}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--accent)}
.field-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:.6rem}
.btn{display:inline-flex;align-items:center;gap:.4rem;padding:.6rem 1.25rem;border:none;border-radius:7px;font-size:.88rem;font-weight:600;cursor:pointer;transition:opacity .15s,transform .1s}
.btn:hover{opacity:.88;transform:translateY(-1px)}
.btn:active{transform:translateY(0)}
.btn:disabled{opacity:.35;cursor:default;transform:none}
.btn-primary{background:var(--accent);color:#000}
.btn-secondary{background:var(--dim);color:var(--text);border:1px solid var(--border)}
.btn-danger{background:rgba(239,68,68,.2);color:var(--danger);border:1px solid rgba(239,68,68,.3)}
.btn-row{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:.85rem}

/* ── tabs ── */
.tabs{display:flex;gap:.4rem;margin-bottom:1rem;border-bottom:1px solid var(--border);padding-bottom:.5rem}
.tab-btn{background:transparent;border:none;padding:.35rem .9rem;border-radius:6px;font-size:.83rem;color:var(--muted);cursor:pointer;font-family:var(--font)}
.tab-btn.active{background:rgba(0,191,255,.15);color:var(--accent);font-weight:600}
.tab-pane{display:none}
.tab-pane.active{display:block}

/* ── progress bar ── */
.prog-wrap{background:var(--dim);border-radius:999px;height:8px;overflow:hidden;margin-top:.4rem}
.prog{height:100%;border-radius:999px;transition:width .6s cubic-bezier(.4,0,.2,1)}

/* ── table ── */
.tbl-wrap{overflow-x:auto;margin-top:.75rem}
table{width:100%;border-collapse:collapse;font-size:.83rem}
thead th{text-align:left;padding:.5rem .75rem;color:var(--muted);font-weight:500;border-bottom:1px solid var(--border);white-space:nowrap}
tbody tr{border-bottom:1px solid var(--border);transition:background .1s}
tbody tr:hover{background:var(--dim)}
tbody td{padding:.45rem .75rem;vertical-align:middle}
.tbl-info{font-size:.75rem;color:var(--muted);margin-top:.5rem}

/* ── alert ── */
.alert{padding:.65rem 1rem;border-radius:7px;font-size:.85rem;margin-top:.75rem;display:none}
.alert.show{display:block}
.alert-error{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);color:var(--danger)}
.alert-success{background:rgba(34,197,94,.1);border:1px solid rgba(34,197,94,.3);color:var(--ok)}

/* ── history ── */
.hist-item{padding:.7rem .9rem;border-radius:7px;border:1px solid var(--border);margin-bottom:.5rem;display:flex;align-items:center;justify-content:space-between;gap:.75rem;font-size:.83rem}
.hist-item:hover{background:var(--dim);cursor:pointer}

/* ── upload zone ── */
.upload-zone{border:2px dashed var(--border);border-radius:9px;padding:2rem;text-align:center;color:var(--muted);font-size:.85rem;cursor:pointer;transition:border-color .2s}
.upload-zone:hover,.upload-zone.drag{border-color:var(--accent);color:var(--accent)}

/* ── scrollbar ── */
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}

/* ── spinner ── */
.spin{display:inline-block;width:14px;height:14px;border:2px solid rgba(0,191,255,.3);border-top-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* ── responsive ── */
@media(max-width:768px){
  .sidebar{display:none}
  .grid-4,.grid-3,.grid-2{grid-template-columns:1fr 1fr}
}
</style>
</head>
<body>
<div class="app-wrap">

<!-- ══ Sidebar ══ -->
<nav class="sidebar">
  <div class="logo">
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#00bfff" stroke-width="2">
      <path d="M12 2L2 7l10 5 10-5-10-5z"/>
      <path d="M2 17l10 5 10-5M2 12l10 5 10-5"/>
    </svg>
    <span>Turbofan<br>Monitor</span>
  </div>
  <button class="nav-item active" onclick="showPage('dashboard')">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>
    Dashboard
  </button>
  <button class="nav-item" onclick="showPage('predict')">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
    Predict
  </button>
  <button class="nav-item" onclick="showPage('batch')">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14,2 14,8 20,8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
    Batch
  </button>
  <button class="nav-item" onclick="showPage('fleet')">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/></svg>
    Fleet
  </button>
  <button class="nav-item" onclick="showPage('history')">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12,6 12,12 16,14"/></svg>
    History
  </button>
</nav>

<!-- ══ Main ══ -->
<div class="main">
  <header>
    <div class="title">NASA C-MAPSS · Turbofan Engine Degradation</div>
    <div class="meta">
      <span><span class="dot"></span> Live</span>
      <span id="hdr-time"></span>
      <span id="hdr-model" style="color:var(--accent)"></span>
    </div>
  </header>

  <!-- ── Dashboard ── -->
  <div class="page active" id="page-dashboard">
    <div class="page-title">Fleet Overview</div>
    <div class="grid-4" id="stat-cards" style="margin-bottom:1rem">
      <div class="stat-card"><div class="stat-val" id="st-engines">—</div><div class="stat-lbl">Test Engines</div></div>
      <div class="stat-card"><div class="stat-val" id="st-acc" style="color:var(--ok)">—</div><div class="stat-lbl">Classifier Accuracy</div></div>
      <div class="stat-card"><div class="stat-val" id="st-mae" style="color:var(--warn)">—</div><div class="stat-lbl">Mean |RUL Error|</div></div>
      <div class="stat-card"><div class="stat-val" id="st-crit" style="color:var(--danger)">—</div><div class="stat-lbl">Critical Engines</div></div>
    </div>
    <div class="grid-2" style="margin-bottom:1rem">
      <div class="card">
        <div class="card-title">Risk Distribution</div>
        <div style="max-width:300px;margin:auto"><canvas id="chart-donut"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title">Predicted vs True RUL (sample)</div>
        <canvas id="chart-scatter" style="max-height:260px"></canvas>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Top 10 Critical Engines</div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Engine</th><th>Fail Prob</th><th>Pred RUL</th><th>True RUL</th><th>Risk</th></tr></thead>
          <tbody id="crit-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- ── Predict ── -->
  <div class="page" id="page-predict">
    <div class="page-title">Single Engine Prediction</div>
    <div class="grid-2" style="align-items:start">
      <div>
        <div class="card" style="margin-bottom:1rem">
          <div class="card-title">Input Mode</div>
          <div class="tabs">
            <button class="tab-btn active" onclick="switchInputTab('manual')">Manual</button>
            <button class="tab-btn" onclick="switchInputTab('paste')">Paste Data</button>
          </div>

          <!-- Manual -->
          <div class="tab-pane active" id="inp-manual">
            <p style="font-size:.78rem;color:var(--muted);margin-bottom:.85rem">
              Fill sensor readings per cycle. Add more cycles for better accuracy (rolling window = 30).
            </p>
            <div id="cycle-rows"></div>
            <div class="btn-row">
              <button class="btn btn-secondary" onclick="addCycleRow()">+ Add Cycle</button>
              <button class="btn btn-danger" onclick="removeCycleRow()">− Remove Last</button>
              <button class="btn btn-secondary" onclick="loadExampleData()">Load Example</button>
            </div>
          </div>

          <!-- Paste -->
          <div class="tab-pane" id="inp-paste">
            <label>CSV rows (unit,cycle,op1,op2,op3,s1…s21) or JSON array</label>
            <textarea id="raw-input" rows="9" placeholder="1,1,-0.0007,-0.0004,100.0,518.67,641.82,..."></textarea>
            <div id="paste-preview" style="font-size:.75rem;color:var(--muted);margin-top:.4rem"></div>
          </div>

          <div class="btn-row">
            <button class="btn btn-primary" id="predict-btn" onclick="submitPredict()">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22,4 12,14.01 9,11.01"/></svg>
              Predict
            </button>
          </div>
          <div class="alert alert-error" id="pred-error"></div>
        </div>
      </div>

      <!-- Results panel -->
      <div id="result-panel" style="display:none">
        <div class="card" style="margin-bottom:1rem">
          <div class="card-title">Failure Probability Gauge</div>
          <div class="gauge-wrap">
            <svg id="gauge-svg" width="200" height="130" viewBox="0 0 200 130">
              <defs>
                <linearGradient id="gauge-grad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%"   stop-color="#22c55e"/>
                  <stop offset="50%"  stop-color="#f59e0b"/>
                  <stop offset="100%" stop-color="#ef4444"/>
                </linearGradient>
              </defs>
              <!-- track -->
              <path d="M20,110 A80,80 0 0,1 180,110" fill="none" stroke="#1e2b3a" stroke-width="16" stroke-linecap="round"/>
              <!-- fill -->
              <path id="gauge-fill" d="M20,110 A80,80 0 0,1 180,110" fill="none" stroke="url(#gauge-grad)" stroke-width="16" stroke-linecap="round"
                    stroke-dasharray="251.2" stroke-dashoffset="251.2" style="transition:stroke-dashoffset .9s cubic-bezier(.4,0,.2,1)"/>
              <!-- needle -->
              <line id="gauge-needle" x1="100" y1="110" x2="100" y2="40"
                    stroke="#fff" stroke-width="2.5" stroke-linecap="round"
                    transform-origin="100 110" style="transition:transform .9s cubic-bezier(.4,0,.2,1)"/>
              <circle cx="100" cy="110" r="5" fill="#fff"/>
              <text id="gauge-pct" x="100" y="96" text-anchor="middle" class="gauge-pct" font-size="22" font-weight="800" fill="#cdd9e5">0%</text>
              <text x="100" y="128" text-anchor="middle" class="gauge-lbl" font-size="10" fill="#637089">FAILURE PROBABILITY</text>
            </svg>
          </div>
        </div>

        <div class="card" style="margin-bottom:1rem">
          <div class="card-title">Prediction Metrics</div>
          <div class="result-grid">
            <div class="r-metric"><div class="r-val" id="r-rul">—</div><div class="r-lbl">Predicted RUL</div></div>
            <div class="r-metric"><div class="r-val" id="r-flag">—</div><div class="r-lbl">Fails ≤ 30 cycles</div></div>
            <div class="r-metric"><div class="r-val"><span class="badge" id="r-risk">—</span></div><div class="r-lbl">Risk Level</div></div>
            <div class="r-metric"><div class="r-val" id="r-cycles">—</div><div class="r-lbl">Cycles Submitted</div></div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">Sensor Z-Score (last cycle)</div>
          <canvas id="chart-sensors" style="max-height:220px"></canvas>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Batch ── -->
  <div class="page" id="page-batch">
    <div class="page-title">Batch Prediction</div>
    <div class="grid-2" style="align-items:start">
      <div class="card">
        <div class="card-title">Upload CSV File</div>
        <p style="font-size:.78rem;color:var(--muted);margin-bottom:1rem">
          CSV must have columns: <code style="color:var(--accent)">unit, cycle, op1, op2, op3, s1…s21</code>.<br>
          Each unique <code style="color:var(--accent)">unit</code> value is treated as one engine.
        </p>
        <div class="upload-zone" id="drop-zone" onclick="document.getElementById('csv-file').click()"
          ondragover="event.preventDefault();this.classList.add('drag')"
          ondragleave="this.classList.remove('drag')"
          ondrop="handleDrop(event)">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" style="margin-bottom:.5rem;opacity:.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17,8 12,3 7,8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
          <div>Click or drag a CSV file here</div>
          <div id="file-name" style="margin-top:.4rem;color:var(--accent);font-size:.8rem"></div>
        </div>
        <input type="file" id="csv-file" accept=".csv" style="display:none" onchange="handleFileSelect(event)">
        <div class="btn-row">
          <button class="btn btn-primary" id="batch-btn" onclick="submitBatch()">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="22,12 18,12 15,21 9,3 6,12 2,12"/></svg>
            Run Batch
          </button>
        </div>
        <div class="alert alert-error" id="batch-error"></div>
      </div>

      <div class="card" id="batch-results-card" style="display:none">
        <div class="card-title">Batch Results <span id="batch-count" style="color:var(--accent)"></span></div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Engine</th><th>Fail Prob</th><th>Pred RUL</th><th>Fails≤30</th><th>Risk</th></tr></thead>
            <tbody id="batch-tbody"></tbody>
          </table>
        </div>
        <div class="btn-row" style="margin-top:.85rem">
          <button class="btn btn-secondary" onclick="downloadBatchCSV()">↓ Download CSV</button>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Fleet ── -->
  <div class="page" id="page-fleet">
    <div class="page-title">Fleet Explorer</div>
    <div class="card">
      <div style="display:flex;gap:.75rem;flex-wrap:wrap;align-items:center;margin-bottom:.85rem">
        <input type="text" id="fleet-q" placeholder="Search engine…" style="max-width:200px" oninput="fleetSearch()">
        <select id="fleet-risk" onchange="fleetSearch()" style="max-width:160px">
          <option value="">All risk levels</option>
          <option value="Critical">Critical</option>
          <option value="High">High</option>
          <option value="Moderate">Moderate</option>
          <option value="Low">Low</option>
        </select>
        <button class="btn btn-secondary" onclick="fleetSearch()">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
          Search
        </button>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Engine</th>
              <th>Fail Prob</th>
              <th style="min-width:140px">Risk Bar</th>
              <th>Fails≤30</th>
              <th>Pred RUL</th>
              <th>True RUL</th>
              <th>Risk</th>
            </tr>
          </thead>
          <tbody id="fleet-tbody"></tbody>
        </table>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;margin-top:.75rem">
        <div class="tbl-info" id="fleet-info"></div>
        <div style="display:flex;gap:.4rem" id="fleet-pagination"></div>
      </div>
    </div>
  </div>

  <!-- ── History ── -->
  <div class="page" id="page-history">
    <div class="page-title">Prediction History <span style="font-size:.8rem;color:var(--muted)">(this session, last 50)</span></div>
    <div class="card">
      <div class="btn-row" style="margin-bottom:.85rem">
        <button class="btn btn-secondary" onclick="loadHistory()">↻ Refresh</button>
        <button class="btn btn-danger" onclick="clearHistory()">✕ Clear</button>
      </div>
      <div id="history-list"><p style="color:var(--muted);font-size:.85rem">No predictions yet.</p></div>
    </div>
  </div>

</div><!-- /main -->
</div><!-- /app-wrap -->

<script>
// ════════════════════════════════════════════════════════════════
// Navigation
// ════════════════════════════════════════════════════════════════
function showPage(id) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('page-' + id).classList.add('active');
  document.querySelectorAll('.nav-item')[
    ['dashboard','predict','batch','fleet','history'].indexOf(id)
  ].classList.add('active');
  if (id === 'fleet') fleetSearch();
  if (id === 'history') loadHistory();
}

// ════════════════════════════════════════════════════════════════
// Header clock
// ════════════════════════════════════════════════════════════════
function tick() {
  document.getElementById('hdr-time').textContent =
    new Date().toLocaleTimeString();
}
setInterval(tick, 1000); tick();

// ════════════════════════════════════════════════════════════════
// Dashboard – load stats & charts
// ════════════════════════════════════════════════════════════════
let donutChart, scatterChart, sensorChart;

async function loadDashboard() {
  const [statsRes, fleetRes] = await Promise.all([
    fetch('/api/stats'), fetch('/api/fleet?limit=200')
  ]);
  const stats = await statsRes.json();
  const fleet = await fleetRes.json();

  document.getElementById('st-engines').textContent = stats.total_test_engines;
  document.getElementById('st-acc').textContent     = stats.accuracy_pct + '%';
  document.getElementById('st-mae').textContent     = stats.mean_abs_rul_error;
  document.getElementById('hdr-model').textContent  = `Features: ${stats.feature_count}`;

  const rd = stats.risk_distribution;
  document.getElementById('st-crit').textContent = rd.Critical || 0;

  // Donut
  if (donutChart) donutChart.destroy();
  donutChart = new Chart(document.getElementById('chart-donut'), {
    type: 'doughnut',
    data: {
      labels: ['Critical','High','Moderate','Low'],
      datasets:[{
        data: [rd.Critical||0, rd.High||0, rd.Moderate||0, rd.Low||0],
        backgroundColor:['#ef4444','#fb923c','#f59e0b','#22c55e'],
        borderWidth:0, hoverOffset:6
      }]
    },
    options:{
      responsive:true, cutout:'65%',
      plugins:{legend:{position:'bottom',labels:{color:'#637089',boxWidth:12,font:{size:11}}},
        tooltip:{callbacks:{label:ctx=>`${ctx.label}: ${ctx.parsed}`}}}
    }
  });

  // Scatter – sample 150
  const rows = fleet.results.slice(0, 150);
  if (scatterChart) scatterChart.destroy();
  scatterChart = new Chart(document.getElementById('chart-scatter'), {
    type: 'scatter',
    data:{datasets:[{
      label:'Engines',
      data: rows.map(r=>({x:r.true_RUL, y:r.predicted_RUL})),
      backgroundColor: rows.map(r=> riskColor(r.risk_level, .5)),
      pointRadius:4, pointHoverRadius:6
    },{
      label:'Perfect', type:'line',
      data:[{x:0,y:0},{x:150,y:150}],
      borderColor:'rgba(255,255,255,.15)', borderDash:[4,4],
      pointRadius:0, fill:false
    }]},
    options:{
      responsive:true, maintainAspectRatio:false,
      scales:{
        x:{title:{display:true,text:'True RUL',color:'#637089'},ticks:{color:'#637089'},grid:{color:'#1e2b3a'}},
        y:{title:{display:true,text:'Predicted RUL',color:'#637089'},ticks:{color:'#637089'},grid:{color:'#1e2b3a'}}
      },
      plugins:{legend:{labels:{color:'#637089',font:{size:11}}}}
    }
  });

  // Top critical table
  const crits = fleet.results
    .filter(r => r.risk_level === 'Critical')
    .sort((a,b) => b.failure_probability - a.failure_probability)
    .slice(0,10);
  document.getElementById('crit-tbody').innerHTML = crits.map(r => `
    <tr>
      <td>${r.engine}</td>
      <td>${pct(r.failure_probability)}</td>
      <td>${r.predicted_RUL}</td>
      <td>${r.true_RUL}</td>
      <td><span class="badge Critical">Critical</span></td>
    </tr>`).join('');
}

function riskColor(rl, a=1) {
  return ({Critical:`rgba(239,68,68,${a})`,High:`rgba(251,146,60,${a})`,
           Moderate:`rgba(245,158,11,${a})`,Low:`rgba(34,197,94,${a})`})[rl]||`rgba(100,100,100,${a})`;
}
function pct(p) { return Math.round(p*100)+'%'; }

// ════════════════════════════════════════════════════════════════
// Predict page – cycle row management
// ════════════════════════════════════════════════════════════════
const FIELDS = ['unit','cycle','op1','op2','op3',
  's1','s2','s3','s4','s5','s6','s7','s8','s9','s10',
  's11','s12','s13','s14','s15','s16','s17','s18','s19','s20','s21'];

const DEFAULTS = {
  unit:1,cycle:1,op1:-0.0007,op2:-0.0004,op3:100.0,
  s1:518.67,s2:641.82,s3:1589.70,s4:1400.60,s5:14.62,
  s6:21.61,s7:554.36,s8:2388.02,s9:9065.00,s10:1.30,
  s11:47.47,s12:521.72,s13:2388.00,s14:8138.62,s15:8.4195,
  s16:0.03,s17:392,s18:2388,s19:100.0,s20:39.06,s21:23.4190
};

let rowCount = 0;

function addCycleRow(vals) {
  rowCount++;
  const v = vals || {...DEFAULTS, cycle: rowCount};
  const wrap = document.getElementById('cycle-rows');
  const div = document.createElement('div');
  div.id = `row-${rowCount}`;
  div.style.cssText = 'margin-bottom:1rem;border:1px solid var(--border);border-radius:8px;padding:.85rem';
  div.innerHTML = `
    <div style="font-size:.75rem;color:var(--muted);margin-bottom:.6rem;font-weight:600">CYCLE ${rowCount}</div>
    <div class="field-grid">
      ${FIELDS.map(f=>`
        <div>
          <label>${f}</label>
          <input type="number" step="any" id="f-${rowCount}-${f}" value="${v[f]??''}">
        </div>`).join('')}
    </div>`;
  wrap.appendChild(div);
}

function removeCycleRow() {
  if (rowCount < 1) return;
  document.getElementById(`row-${rowCount}`)?.remove();
  rowCount--;
}

function readRows() {
  const rows = [];
  for (let i = 1; i <= rowCount; i++) {
    if (!document.getElementById(`row-${i}`)) continue;
    const row = {};
    FIELDS.forEach(f => { row[f] = parseFloat(document.getElementById(`f-${i}-${f}`).value); });
    rows.push(row);
  }
  return rows;
}

function loadExampleData() {
  document.getElementById('cycle-rows').innerHTML = '';
  rowCount = 0;
  for (let c = 1; c <= 5; c++) addCycleRow({...DEFAULTS, cycle: c});
}

function switchInputTab(name) {
  document.querySelectorAll('#page-predict .tab-btn').forEach((b,i)=>
    b.classList.toggle('active',(i===0&&name==='manual')||(i===1&&name==='paste')));
  document.getElementById('inp-manual').classList.toggle('active', name==='manual');
  document.getElementById('inp-paste').classList.toggle('active',  name==='paste');
}

// ════════════════════════════════════════════════════════════════
// Predict – submit
// ════════════════════════════════════════════════════════════════
async function submitPredict() {
  const btn = document.getElementById('predict-btn');
  const err = document.getElementById('pred-error');
  err.className = 'alert alert-error';

  const isManual = document.getElementById('inp-manual').classList.contains('active');
  let cycles;
  if (isManual) {
    cycles = readRows();
    if (!cycles.length) { showAlert(err,'Add at least one cycle row.'); return; }
  } else {
    const raw = document.getElementById('raw-input').value.trim();
    if (!raw) { showAlert(err,'Paste some data.'); return; }
    try { cycles = parsePaste(raw); } catch(e){ showAlert(err,'Parse error: '+e.message); return; }
  }

  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span> Predicting…';
  try {
    const res  = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({cycles})});
    const data = await res.json();
    if (!res.ok) { showAlert(err, data.error||'Server error'); return; }
    renderResult(data);
  } catch(e) {
    showAlert(err,'Network error: '+e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22,4 12,14.01 9,11.01"/></svg> Predict';
  }
}

function parsePaste(raw) {
  if (raw.startsWith('[') || raw.startsWith('{')) return JSON.parse(raw);
  return raw.split('\n').filter(l=>l.trim()).map(line=>{
    const parts = line.split(/[,\t]+/);
    const obj={};
    FIELDS.forEach((f,i)=>{ obj[f]=parseFloat(parts[i]); });
    return obj;
  });
}

function renderResult(d) {
  document.getElementById('result-panel').style.display = 'block';

  // Gauge
  const p = d.failure_probability;
  const arcLen = 251.2;
  const offset = arcLen * (1 - p);
  document.getElementById('gauge-fill').style.strokeDashoffset = offset;
  const angle = -90 + p * 180;
  document.getElementById('gauge-needle').setAttribute('transform', `rotate(${angle},100,110)`);
  document.getElementById('gauge-pct').textContent = Math.round(p*100)+'%';

  // Metrics
  document.getElementById('r-rul').textContent    = d.predicted_RUL + ' cyc';
  document.getElementById('r-flag').textContent   = d.fails_within_30_cycles ? '⚠ Yes' : '✓ No';
  document.getElementById('r-cycles').textContent = d.cycles_submitted;
  const rEl = document.getElementById('r-risk');
  rEl.textContent = d.risk_level; rEl.className = 'badge '+d.risk_level;

  // Sensor chart
  const labels = Object.keys(d.sensor_z_scores);
  const vals   = Object.values(d.sensor_z_scores);
  const colors = vals.map(v => v > 2 ? 'rgba(239,68,68,.8)' : v > 1 ? 'rgba(245,158,11,.8)' : 'rgba(0,191,255,.7)');
  if (sensorChart) sensorChart.destroy();
  sensorChart = new Chart(document.getElementById('chart-sensors'), {
    type:'bar',
    data:{
      labels,
      datasets:[{label:'Z-Score', data:vals, backgroundColor:colors, borderRadius:4}]
    },
    options:{
      responsive:true, maintainAspectRatio:false,
      scales:{
        x:{ticks:{color:'#637089',font:{size:10}},grid:{color:'#1e2b3a'}},
        y:{ticks:{color:'#637089'},grid:{color:'#1e2b3a'},
           title:{display:true,text:'Std deviations from mean',color:'#637089',font:{size:10}}}
      },
      plugins:{legend:{display:false}}
    }
  });
}

// ════════════════════════════════════════════════════════════════
// Batch
// ════════════════════════════════════════════════════════════════
let batchFile = null, batchResultData = [];

function handleFileSelect(evt) {
  batchFile = evt.target.files[0];
  document.getElementById('file-name').textContent = batchFile ? batchFile.name : '';
}
function handleDrop(evt) {
  evt.preventDefault();
  document.getElementById('drop-zone').classList.remove('drag');
  batchFile = evt.dataTransfer.files[0];
  document.getElementById('file-name').textContent = batchFile ? batchFile.name : '';
}

async function submitBatch() {
  const btn = document.getElementById('batch-btn');
  const err = document.getElementById('batch-error');
  err.className = 'alert alert-error';
  if (!batchFile) { showAlert(err,'Select a CSV file first.'); return; }

  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span> Running…';
  const fd = new FormData();
  fd.append('file', batchFile);
  try {
    const res  = await fetch('/api/batch_predict', {method:'POST', body:fd});
    const data = await res.json();
    if (!res.ok) { showAlert(err, data.error||'Server error'); return; }
    batchResultData = data.results;
    renderBatchResults(data);
  } catch(e) {
    showAlert(err,'Network error: '+e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="22,12 18,12 15,21 9,3 6,12 2,12"/></svg> Run Batch';
  }
}

function renderBatchResults(data) {
  document.getElementById('batch-results-card').style.display = 'block';
  document.getElementById('batch-count').textContent = `(${data.count} engines)`;
  document.getElementById('batch-tbody').innerHTML = data.results.map(r => r.error
    ? `<tr><td>${r.engine_id}</td><td colspan="4" style="color:var(--danger)">${r.error}</td></tr>`
    : `<tr>
        <td>${r.engine_id}</td>
        <td>${pct(r.failure_probability)}</td>
        <td>${r.predicted_RUL}</td>
        <td>${r.fails_within_30_cycles ? '⚠ Yes' : '✓ No'}</td>
        <td><span class="badge ${r.risk_level}">${r.risk_level}</span></td>
       </tr>`).join('');
}

function downloadBatchCSV() {
  const rows = batchResultData.map(r =>
    [r.engine_id, r.failure_probability, r.predicted_RUL,
     r.fails_within_30_cycles, r.risk_level, r.timestamp||''].join(','));
  const csv = 'engine_id,failure_probability,predicted_RUL,fails_within_30,risk_level,timestamp\n' + rows.join('\n');
  const a = document.createElement('a');
  a.href = 'data:text/csv;charset=utf-8,' + encodeURIComponent(csv);
  a.download = 'batch_results.csv'; a.click();
}

// ════════════════════════════════════════════════════════════════
// Fleet
// ════════════════════════════════════════════════════════════════
let fleetPage = 1;

async function fleetSearch(page) {
  fleetPage = page || 1;
  const q    = document.getElementById('fleet-q').value.trim();
  const risk = document.getElementById('fleet-risk').value;
  const url  = `/api/fleet?page=${fleetPage}&limit=50&q=${encodeURIComponent(q)}&risk=${risk}`;
  const data = await fetch(url).then(r=>r.json());

  document.getElementById('fleet-tbody').innerHTML = data.results.map(r => {
    const p = Math.round(r.failure_probability * 100);
    const barColor = riskColor(r.risk_level);
    return `<tr>
      <td>${r.engine}</td>
      <td>${p}%</td>
      <td style="min-width:140px">
        <div class="prog-wrap"><div class="prog" style="width:${p}%;background:${barColor}"></div></div>
      </td>
      <td>${r.fails_within_30 ? '⚠ Yes' : '✓ No'}</td>
      <td>${r.predicted_RUL}</td>
      <td>${r.true_RUL}</td>
      <td><span class="badge ${r.risk_level}">${r.risk_level}</span></td>
    </tr>`;
  }).join('');

  document.getElementById('fleet-info').textContent =
    `Page ${data.page}/${data.pages} · ${data.total} engines`;

  // Pagination buttons
  const pg = document.getElementById('fleet-pagination');
  pg.innerHTML = '';
  for (let i = 1; i <= Math.min(data.pages, 10); i++) {
    const btn = document.createElement('button');
    btn.className = 'btn btn-secondary';
    btn.style.cssText = 'padding:.3rem .65rem;font-size:.78rem' + (i===data.page?';background:var(--accent);color:#000':'');
    btn.textContent = i;
    btn.onclick = () => fleetSearch(i);
    pg.appendChild(btn);
  }
}

// ════════════════════════════════════════════════════════════════
// History
// ════════════════════════════════════════════════════════════════
async function loadHistory() {
  const data = await fetch('/api/history').then(r=>r.json());
  const list = document.getElementById('history-list');
  if (!data.predictions.length) {
    list.innerHTML = '<p style="color:var(--muted);font-size:.85rem">No predictions yet.</p>';
    return;
  }
  list.innerHTML = data.predictions.map(p => `
    <div class="hist-item">
      <div>
        <div style="font-weight:600">${p.engine_id}</div>
        <div style="font-size:.75rem;color:var(--muted)">${p.timestamp ? new Date(p.timestamp).toLocaleString() : ''}</div>
      </div>
      <div style="text-align:right">
        <div style="font-size:1.1rem;font-weight:700">${pct(p.failure_probability)}</div>
        <span class="badge ${p.risk_level}">${p.risk_level}</span>
      </div>
      <div style="text-align:right">
        <div style="font-size:.8rem;color:var(--muted)">RUL</div>
        <div style="font-weight:600">${p.predicted_RUL}</div>
      </div>
    </div>`).join('');
}

async function clearHistory() {
  // just reload (server-side history is deque, can't clear via API in this demo)
  document.getElementById('history-list').innerHTML =
    '<p style="color:var(--muted);font-size:.85rem">No predictions yet.</p>';
}

// ════════════════════════════════════════════════════════════════
// Helpers
// ════════════════════════════════════════════════════════════════
function showAlert(el, msg) {
  el.textContent = '⚠ ' + msg;
  el.classList.add('show');
}

// ════════════════════════════════════════════════════════════════
// Init
// ════════════════════════════════════════════════════════════════
addCycleRow();
loadDashboard();
</script>
</body>
</html>
"""

# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
_start_time = time.time()

app = create_app()

if __name__ == "__main__":
    # pre-warm caches
    load_model()
    load_test_df()
    print("\n" + "═"*55)
    print("  NASA Turbofan Engine Degradation Monitor")
    print("  http://127.0.0.1:5000")
    print("═"*55 + "\n")
    app.run(debug=True, port=5000, use_reloader=False)
