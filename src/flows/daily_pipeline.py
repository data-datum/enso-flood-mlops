import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from loguru import logger

from src.common.db import get_connection
from src.common.time_utils import today_ar
from src.db.init_db import init_database
from src.features.build_features import run_feature_pipeline
from src.inference.alerts import evaluate_alerts
from src.inference.predict_15d import run_daily_inference
from src.ingestion.fetch_hydro import run_daily_ingestion
from src.models.evaluate_shadow import evaluate_and_promote_shadow

DRIFT_FEATURES = ["river_level_m", "precip_acc_7d", "oni_index"]

MAX_OBS_LAG_DAYS = 2 # coherente con forward_fill(limit=2) de build_features

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index para detectar data drift."""
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return 0.0

    exp_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-4, 1.0)
    act_pct = np.clip(act_pct, 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def check_feature_drift(recent_days: int = 30, min_baseline_rows: int = 90) -> dict[str, float]:
    """PSI por estación: últimos `recent_days` días vs. historia previa."""
    con = get_connection()
    try:
        df = con.sql(
            f"""
            SELECT event_date, station_id, {", ".join(DRIFT_FEATURES)}
            FROM feature_store_daily
            """
        ).df()
    finally:
        con.close()

    if df.empty:
        return {}

    df["event_date"] = pd.to_datetime(df["event_date"])
    cutoff = df["event_date"].max() - pd.Timedelta(days=recent_days)

    report: dict[str, float] = {}
    for station_id, g in df.groupby("station_id"):
        baseline = g[g["event_date"] <= cutoff]
        recent = g[g["event_date"] > cutoff]
        if len(baseline) < min_baseline_rows:
            continue
        for col in DRIFT_FEATURES:
            psi = compute_psi(
                baseline[col].dropna().to_numpy(),
                recent[col].dropna().to_numpy(),
            )
            report[f"{station_id}:{col}"] = round(psi, 4)

    logger.info(f"[Drift PSI {recent_days}d] {report}")
    return report


def assert_fresh_inputs() -> None:
    today = today_ar()
    con = get_connection()
    try:
        n_fc = con.execute(
            "SELECT COUNT(*) FROM forecast_inputs WHERE issued_date = ?", [today]
        ).fetchall()[0][0]
        last_by_station = con.execute(
            "SELECT station_id, MAX(event_date) FROM raw_observations "
            "WHERE river_level_m IS NOT NULL GROUP BY station_id"
        ).fetchall()
    finally:
        con.close()

    if n_fc == 0:
        raise RuntimeError(f"No hay pronóstico de lluvia emitido para {today}.")
    stale = [(s, str(d)) for s, d in last_by_station if (today - d).days > MAX_OBS_LAG_DAYS]
    if not last_by_station or stale:
        raise RuntimeError(f"Niveles de río desactualizados (>{MAX_OBS_LAG_DAYS}d): {stale}")


def run_step(name: str, fn, critical: bool = True):
    """Ejecuta un paso con log y tiempos. Si es crítico, propaga el error."""
    t0 = time.perf_counter()
    logger.info(f"▶ {name}")
    try:
        result = fn()
    except Exception:
        logger.exception(f"✖ {name} falló")
        if critical:
            raise
        return None
    logger.info(f"✔ {name} ({time.perf_counter() - t0:.1f}s)")
    return result


def run_end_to_end_pipeline() -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    logger.info(f"=== PIPELINE DIARIO ENSO-FLOOD ({started_at}) ===")

    run_step("0. Inicializar esquema", init_database)
    run_step("1. Ingesta diaria", run_daily_ingestion)
    run_step("2. Feature store", run_feature_pipeline)
    run_step("3. Chequeo de frescura de insumos", assert_fresh_inputs)

    retro_metrics = run_step("4. Evaluación shadow", evaluate_and_promote_shadow, critical=False)
    drift_metrics = run_step("5. Drift PSI", check_feature_drift, critical=False)

    preds_df = run_step("6. Inferencia 1..15d", run_daily_inference)
    issued_today = today_ar().isoformat()
    alerts = run_step(
        "7. Alertas",
        lambda: evaluate_alerts(issued_date=issued_today, notify=True),
    )

    logger.success("=== PIPELINE DIARIO FINALIZADO ===")
    return {
        "started_at": started_at,
        "predictions_generated": len(preds_df),
        "retro_metrics": retro_metrics,
        "drift_psi": drift_metrics,
        "alerts_count": len(alerts),
    }


if __name__ == "__main__":
    run_end_to_end_pipeline()