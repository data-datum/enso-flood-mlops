import hmac
import os
from datetime import date, datetime, timedelta, timezone

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Query, Security, status
from fastapi.responses import PlainTextResponse
from fastapi.security import APIKeyHeader

from src.common.db import get_connection
from src.inference.alerts import classify_enso_regime, evaluate_alerts

app = FastAPI(
    title="ENSO & Paraná-Uruguay 15-Day Flood Forecasting API",
    version="1.0.0",
    description="Pronóstico hidrológico cuantílico (P10/P50/P90) acoplado al índice ENSO (ONI).",
)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(provided_key: str | None = Security(_api_key_header)) -> None:
    """Exige X-API-Key solo si la variable de entorno API_KEY está definida."""
    expected_key = os.getenv("API_KEY", "").strip()
    if not expected_key:
        return
    if not provided_key or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida o faltante (header X-API-Key).",
        )


def _safe_scalar(con: duckdb.DuckDBPyConnection, query: str):
    try:
        rows = con.sql(query).fetchall()
        return rows[0][0] if rows else None
    except duckdb.CatalogException:
        return None


def _to_epoch_seconds(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day, tzinfo=timezone.utc).timestamp()
    return None


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@app.get("/health")
def health_check() -> dict:
    con = get_connection(read_only=True)
    try:
        latest_obs = _safe_scalar(con, "SELECT MAX(event_date) FROM feature_store_daily")
        latest_fc = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )
    finally:
        con.close()

    return {
        "status": "ok",
        "latest_observation_date": str(latest_obs) if latest_obs is not None else None,
        "latest_forecast_date": str(latest_fc) if latest_fc is not None else None,
    }


@app.get("/stations", dependencies=[Depends(verify_api_key)])
def list_stations() -> list[dict]:
    con = get_connection(read_only=True)
    try:
        df = con.sql(
            """
            SELECT
                station_id,
                name,
                river,
                CAST(lat AS DOUBLE) AS lat,
                CAST(lon AS DOUBLE) AS lon,
                CAST(alert_threshold_m AS DOUBLE) AS alert_threshold_m,
                CAST(evacuation_threshold_m AS DOUBLE) AS evacuation_threshold_m
            FROM stations
            ORDER BY station_id
            """
        ).df()
    except duckdb.CatalogException as exc:
        raise HTTPException(status_code=404, detail="Tabla stations no inicializada.") from exc
    finally:
        con.close()

    return df.to_dict(orient="records")


@app.get("/overview", dependencies=[Depends(verify_api_key)])
def get_stations_overview(alias: str = "@champion") -> list[dict]:
    """Resumen por estación para tablas y paneles ejecutivos (Grafana Infinity)."""
    con = get_connection(read_only=True)
    try:
        latest_fc_date = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )
        oni_raw = _safe_scalar(
            con,
            "SELECT CAST(oni_index AS DOUBLE) FROM feature_store_daily "
            "WHERE oni_index IS NOT NULL ORDER BY event_date DESC LIMIT 1",
        )
        oni_val = float(oni_raw) if oni_raw is not None else 0.0
        is_el_nino = oni_val >= 0.5

        rows = con.execute(
            """
            WITH latest_obs AS (
                SELECT
                    station_id,
                    event_date AS latest_obs_date,
                    CAST(river_level_m AS DOUBLE) AS latest_level_m,
                    ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY event_date DESC) AS rn
                FROM raw_observations
                WHERE river_level_m IS NOT NULL
            ),
            latest_fc AS (
                SELECT
                    station_id,
                    CAST(forecast_issued_at AS DATE) AS issued_date,
                    MAX(model_version) AS model_version,
                    MAX(pred_p50) AS peak_p50_m,
                    MAX(pred_p90) AS peak_p90_m,
                    MAX(flood_prob) AS max_flood_prob
                FROM prediction_logs
                WHERE CAST(forecast_issued_at AS DATE) = ?
                  AND model_alias = ?
                GROUP BY station_id, CAST(forecast_issued_at AS DATE)
            )
            SELECT
                s.station_id,
                s.name AS station_name,
                s.river,
                CAST(o.latest_obs_date AS VARCHAR) AS latest_obs_date,
                o.latest_level_m,
                CAST(f.issued_date AS VARCHAR) AS issued_date,
                f.model_version,
                f.peak_p50_m,
                f.peak_p90_m,
                f.max_flood_prob,
                CAST(s.alert_threshold_m AS DOUBLE) AS alert_threshold_m,
                CAST(s.evacuation_threshold_m AS DOUBLE) AS evacuation_threshold_m
            FROM stations s
            LEFT JOIN latest_obs o ON s.station_id = o.station_id AND o.rn = 1
            LEFT JOIN latest_fc f ON s.station_id = f.station_id
            ORDER BY s.station_id
            """,
            [latest_fc_date, alias],
        ).fetchall()
    except duckdb.CatalogException as exc:
        raise HTTPException(
            status_code=404, detail="Base sin tablas inicializadas."
        ) from exc
    finally:
        con.close()

    results: list[dict] = []
    for (
        station_id,
        station_name,
        river,
        latest_obs_date,
        latest_level_m,
        issued_date,
        model_version,
        peak_p50_m,
        peak_p90_m,
        max_flood_prob,
        alert_th,
        evac_th,
    ) in rows:
        eval_peak = peak_p90_m if is_el_nino else peak_p50_m
        if eval_peak is None:
            status = "SIN_DATOS"
        elif eval_peak >= evac_th:
            status = "EVACUACION"
        elif eval_peak >= alert_th:
            status = "ALERTA"
        else:
            status = "NORMAL"

        results.append(
            {
                "station_id": station_id,
                "station_name": station_name,
                "river": river,
                "status": status,
                "latest_obs_date": latest_obs_date,
                "latest_level_m": round(float(latest_level_m), 2) if latest_level_m is not None else None,
                "peak_p50_m": round(float(peak_p50_m), 2) if peak_p50_m is not None else None,
                "peak_p90_m": round(float(peak_p90_m), 2) if peak_p90_m is not None else None,
                "max_flood_prob": round(float(max_flood_prob), 4) if max_flood_prob is not None else None,
                "alert_threshold_m": float(alert_th),
                "evacuation_threshold_m": float(evac_th),
                "issued_date": issued_date,
                "model_version": model_version,
            }
        )
    return results


@app.get("/series/{station_id}", dependencies=[Depends(verify_api_key)])
def get_station_series(
    station_id: str,
    days_back: int = Query(default=30, ge=1, le=365),
    alias: str = "@champion",
) -> list[dict]:
    """Serie temporal unificada (histórico observado + pronóstico 15d P10/P50/P90) para graficar."""
    st_upper = station_id.upper()
    con = get_connection(read_only=True)
    try:
        st_rows = con.execute(
            """
            SELECT
                station_id,
                name,
                CAST(alert_threshold_m AS DOUBLE) AS alert_threshold_m,
                CAST(evacuation_threshold_m AS DOUBLE) AS evacuation_threshold_m
            FROM stations
            WHERE station_id = ?
            """,
            [st_upper],
        ).fetchall()
        if not st_rows:
            raise HTTPException(
                status_code=404, detail=f"Estación '{station_id}' no encontrada."
            )

        _, station_name, alert_th, evac_th = st_rows[0]

        latest_obs_date = con.execute(
            "SELECT MAX(event_date) FROM raw_observations "
            "WHERE station_id = ? AND river_level_m IS NOT NULL",
            [st_upper],
        ).fetchall()[0][0]

        latest_fc_date = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )

        obs_map: dict[date, float] = {}
        if latest_obs_date is not None:
            start_obs = latest_obs_date - timedelta(days=days_back)
            obs_rows = con.execute(
                """
                SELECT event_date, CAST(river_level_m AS DOUBLE) AS river_level_m
                FROM raw_observations
                WHERE station_id = ?
                  AND river_level_m IS NOT NULL
                  AND event_date >= ?
                ORDER BY event_date
                """,
                [st_upper, start_obs],
            ).fetchall()
            for ev_date, level_m in obs_rows:
                obs_map[ev_date] = float(level_m)

        fc_map: dict[date, tuple[int, float, float, float, float]] = {}
        if latest_fc_date is not None:
            fc_rows = con.execute(
                """
                SELECT
                    target_date,
                    horizon_day,
                    CAST(pred_p10 AS DOUBLE) AS pred_p10,
                    CAST(pred_p50 AS DOUBLE) AS pred_p50,
                    CAST(pred_p90 AS DOUBLE) AS pred_p90,
                    CAST(flood_prob AS DOUBLE) AS flood_prob
                FROM prediction_logs
                WHERE station_id = ?
                  AND model_alias = ?
                  AND CAST(forecast_issued_at AS DATE) = ?
                ORDER BY target_date
                """,
                [st_upper, alias, latest_fc_date],
            ).fetchall()
            for t_date, h_day, p10, p50, p90, fprob in fc_rows:
                fc_map[t_date] = (int(h_day), float(p10), float(p50), float(p90), float(fprob))
    except duckdb.CatalogException as exc:
        raise HTTPException(
            status_code=404, detail="Base sin tablas de observaciones o pronóstico inicializadas."
        ) from exc
    finally:
        con.close()

    all_dates = sorted(set(obs_map.keys()) | set(fc_map.keys()))
    if not all_dates:
        raise HTTPException(
            status_code=404, detail=f"Sin datos históricos ni pronósticos para '{station_id}'."
        )

    series: list[dict] = []
    for d in all_dates:
        obs_val = obs_map.get(d)
        fc_val = fc_map.get(d)
        series.append(
            {
                "date": f"{d.isoformat()}T00:00:00Z",
                "station_id": st_upper,
                "station_name": station_name,
                "observed_m": round(obs_val, 3) if obs_val is not None else None,
                "horizon_day": fc_val[0] if fc_val is not None else None,
                "pred_p10": round(fc_val[1], 3) if fc_val is not None else None,
                "pred_p50": round(fc_val[2], 3) if fc_val is not None else None,
                "pred_p90": round(fc_val[3], 3) if fc_val is not None else None,
                "flood_prob": round(fc_val[4], 4) if fc_val is not None else None,
                "alert_threshold_m": float(alert_th),
                "evacuation_threshold_m": float(evac_th),
            }
        )
    return series


@app.get("/forecast/{station_id}", dependencies=[Depends(verify_api_key)])
def get_station_forecast(station_id: str, alias: str = "@champion") -> dict:
    con = get_connection(read_only=True)
    try:
        latest_date = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )
        if latest_date is None:
            raise HTTPException(
                status_code=404, detail="Todavía no hay pronósticos emitidos."
            )

        df = con.execute(
            """
            SELECT
                p.station_id,
                p.horizon_day,
                CAST(p.target_date AS VARCHAR) AS target_date,
                p.pred_p10,
                p.pred_p50,
                p.pred_p90,
                p.flood_prob,
                p.model_version,
                p.model_alias,
                CAST(s.alert_threshold_m AS DOUBLE) AS alert_threshold_m,
                CAST(s.evacuation_threshold_m AS DOUBLE) AS evacuation_threshold_m
            FROM prediction_logs p
            INNER JOIN stations s ON p.station_id = s.station_id
            WHERE p.station_id = ?
              AND p.model_alias = ?
              AND CAST(p.forecast_issued_at AS DATE) = ?
            ORDER BY p.horizon_day
            """,
            [station_id.upper(), alias, latest_date],
        ).df()
    except duckdb.CatalogException as exc:
        raise HTTPException(
            status_code=404, detail="Base sin tablas de pronóstico inicializadas."
        ) from exc
    finally:
        con.close()

    if df.empty:
        raise HTTPException(
            status_code=404, detail=f"Sin pronósticos para estación '{station_id}'."
        )

    return {
        "station_id": station_id.upper(),
        "issued_date": str(latest_date),
        "model_alias": alias,
        "model_version": df["model_version"].iloc[0],
        "alert_threshold_m": float(df["alert_threshold_m"].iloc[0]),
        "evacuation_threshold_m": float(df["evacuation_threshold_m"].iloc[0]),
        "forecast_15d": df[
            ["horizon_day", "target_date", "pred_p10", "pred_p50", "pred_p90", "flood_prob"]
        ].to_dict(orient="records"),
    }


@app.get("/alerts/latest", dependencies=[Depends(verify_api_key)])
def get_latest_alerts() -> dict:
    try:
        messages = evaluate_alerts(notify=False)
    except (RuntimeError, duckdb.CatalogException) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"alerts": messages}


@app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(verify_api_key)])
def prometheus_metrics() -> str:
    con = get_connection(read_only=True)
    try:
        oni_raw = _safe_scalar(
            con,
            "SELECT CAST(oni_index AS DOUBLE) FROM feature_store_daily "
            "WHERE oni_index IS NOT NULL ORDER BY event_date DESC LIMIT 1",
        )
        oni_val = float(oni_raw) if oni_raw is not None else 0.0

        latest_obs_date = _safe_scalar(
            con, "SELECT MAX(event_date) FROM raw_observations WHERE river_level_m IS NOT NULL"
        )
        latest_fc_ts = _safe_scalar(con, "SELECT MAX(forecast_issued_at) FROM prediction_logs")
        latest_date = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )

        station_meta: list[tuple] = []
        latest_levels: list[tuple] = []
        max_probs: list[tuple] = []
        horizon_rows: list[tuple] = []

        try:
            station_meta = con.sql(
                """
                SELECT
                    station_id,
                    name,
                    CAST(alert_threshold_m AS DOUBLE),
                    CAST(evacuation_threshold_m AS DOUBLE)
                FROM stations
                ORDER BY station_id
                """
            ).fetchall()
        except duckdb.CatalogException:
            station_meta = []

        try:
            latest_levels = con.sql(
                """
                WITH ranked AS (
                    SELECT
                        r.station_id,
                        s.name,
                        CAST(r.river_level_m AS DOUBLE) AS river_level_m,
                        ROW_NUMBER() OVER (PARTITION BY r.station_id ORDER BY r.event_date DESC) AS rn
                    FROM raw_observations r
                    INNER JOIN stations s ON r.station_id = s.station_id
                    WHERE r.river_level_m IS NOT NULL
                )
                SELECT station_id, name, river_level_m
                FROM ranked
                WHERE rn = 1
                ORDER BY station_id
                """
            ).fetchall()
        except duckdb.CatalogException:
            latest_levels = []

        if latest_date is not None:
            max_probs = con.execute(
                """
                SELECT
                    p.station_id,
                    MAX(p.flood_prob) AS max_flood_prob,
                    MAX(p.pred_p50) AS peak_p50_m,
                    MAX(p.pred_p90) AS peak_p90_m
                FROM prediction_logs p
                WHERE CAST(p.forecast_issued_at AS DATE) = ?
                  AND p.model_alias = '@champion'
                GROUP BY p.station_id
                ORDER BY p.station_id
                """,
                [latest_date],
            ).fetchall()

            horizon_rows = con.execute(
                """
                SELECT
                    p.station_id,
                    p.horizon_day,
                    CAST(p.pred_p50 AS DOUBLE) AS pred_p50,
                    CAST(p.flood_prob AS DOUBLE) AS flood_prob
                FROM prediction_logs p
                WHERE CAST(p.forecast_issued_at AS DATE) = ?
                  AND p.model_alias = '@champion'
                ORDER BY p.station_id, p.horizon_day
                """,
                [latest_date],
            ).fetchall()
    finally:
        con.close()

    regime = classify_enso_regime(oni_val)
    lines = [
        "# HELP enso_oni_index Current Oceanic Nino Index (Celsius)",
        "# TYPE enso_oni_index gauge",
        f'enso_oni_index{{regime="{regime}"}} {oni_val:.2f}',
        "# HELP station_max_flood_prob_15d Maximum 15-day flood exceedance probability",
        "# TYPE station_max_flood_prob_15d gauge",
    ]
    for st_id, max_prob, _, _ in max_probs:
        lines.append(
            f'station_max_flood_prob_15d{{station_id="{st_id}"}} {float(max_prob):.4f}'
        )

    lines.append("# HELP station_peak_p50_meters Peak 15-day P50 river level forecast in meters")
    lines.append("# TYPE station_peak_p50_meters gauge")
    for st_id, _, peak_p50, _ in max_probs:
        lines.append(
            f'station_peak_p50_meters{{station_id="{st_id}"}} {float(peak_p50):.4f}'
        )

    lines.append("# HELP station_peak_p90_meters Peak 15-day P90 river level forecast in meters")
    lines.append("# TYPE station_peak_p90_meters gauge")
    for st_id, _, _, peak_p90 in max_probs:
        lines.append(
            f'station_peak_p90_meters{{station_id="{st_id}"}} {float(peak_p90):.4f}'
        )

    lines.append("# HELP station_latest_river_level_meters Latest observed river level in meters")
    lines.append("# TYPE station_latest_river_level_meters gauge")
    for st_id, st_name, level_m in latest_levels:
        lines.append(
            f'station_latest_river_level_meters{{station_id="{st_id}",station_name="{_prom_escape(st_name)}"}} {float(level_m):.4f}'
        )

    lines.append("# HELP station_alert_threshold_meters Official alert river level threshold in meters")
    lines.append("# TYPE station_alert_threshold_meters gauge")
    for st_id, st_name, alert_th, _ in station_meta:
        lines.append(
            f'station_alert_threshold_meters{{station_id="{st_id}",station_name="{_prom_escape(st_name)}"}} {float(alert_th):.4f}'
        )

    lines.append("# HELP station_evacuation_threshold_meters Official evacuation river level threshold in meters")
    lines.append("# TYPE station_evacuation_threshold_meters gauge")
    for st_id, st_name, _, evac_th in station_meta:
        lines.append(
            f'station_evacuation_threshold_meters{{station_id="{st_id}",station_name="{_prom_escape(st_name)}"}} {float(evac_th):.4f}'
        )

    lines.append("# HELP station_forecast_p50_meters 15-day P50 river level forecast by horizon day")
    lines.append("# TYPE station_forecast_p50_meters gauge")
    for st_id, h_day, p50, _ in horizon_rows:
        lines.append(
            f'station_forecast_p50_meters{{station_id="{st_id}",horizon_day="{int(h_day)}"}} {float(p50):.4f}'
        )

    lines.append("# HELP station_forecast_flood_prob 15-day flood exceedance probability by horizon day")
    lines.append("# TYPE station_forecast_flood_prob gauge")
    for st_id, h_day, _, fprob in horizon_rows:
        lines.append(
            f'station_forecast_flood_prob{{station_id="{st_id}",horizon_day="{int(h_day)}"}} {float(fprob):.4f}'
        )

    obs_epoch = _to_epoch_seconds(latest_obs_date)
    if obs_epoch is not None:
        lines.append("# HELP enso_pipeline_last_observation_timestamp_seconds Unix timestamp of latest river observation")
        lines.append("# TYPE enso_pipeline_last_observation_timestamp_seconds gauge")
        lines.append(f"enso_pipeline_last_observation_timestamp_seconds {obs_epoch:.0f}")

    fc_epoch = _to_epoch_seconds(latest_fc_ts)
    if fc_epoch is not None:
        lines.append("# HELP enso_pipeline_last_forecast_timestamp_seconds Unix timestamp of latest 15-day forecast run")
        lines.append("# TYPE enso_pipeline_last_forecast_timestamp_seconds gauge")
        lines.append(f"enso_pipeline_last_forecast_timestamp_seconds {fc_epoch:.0f}")

    return "\n".join(lines) + "\n"

