import argparse
import os
import time
from datetime import date, datetime, timezone

import duckdb
import requests
from dotenv import load_dotenv
from loguru import logger

from src.common.db import get_connection
from src.inference.alerts import classify_enso_regime

load_dotenv()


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


def _escape_tag(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace(",", "\\,")
        .replace("=", "\\=")
        .replace(" ", "\\ ")
    )


def build_influx_lines(timestamp_ns: int | None = None) -> list[str]:
    """
    Construye líneas en Influx Line Protocol mapeadas 1:1 a los nombres
    de métricas Prometheus usados por el dashboard de Grafana Cloud:
      measurement + "_" + field_name -> nombre de métrica Prometheus.
    """
    ts_ns = timestamp_ns if timestamp_ns is not None else time.time_ns()

    con = get_connection(read_only=True)
    try:
        oni_raw = _safe_scalar(
            con,
            "SELECT CAST(oni_index AS DOUBLE) FROM feature_store_daily "
            "WHERE oni_index IS NOT NULL ORDER BY event_date DESC LIMIT 1",
        )
        oni_val = float(oni_raw) if oni_raw is not None else 0.0

        latest_obs_date = _safe_scalar(
            con,
            "SELECT MAX(event_date) FROM raw_observations WHERE river_level_m IS NOT NULL",
        )
        latest_fc_ts = _safe_scalar(
            con, "SELECT MAX(forecast_issued_at) FROM prediction_logs"
        )
        latest_date = _safe_scalar(
            con, "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
        )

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

        max_probs = []
        if latest_date is not None:
            max_probs = con.execute(
                """
                SELECT
                    station_id,
                    MAX(flood_prob) AS max_flood_prob,
                    MAX(pred_p50) AS peak_p50_m,
                    MAX(pred_p90) AS peak_p90_m
                FROM prediction_logs
                WHERE CAST(forecast_issued_at AS DATE) = ?
                  AND model_alias = '@champion'
                GROUP BY station_id
                ORDER BY station_id
                """,
                [latest_date],
            ).fetchall()
    finally:
        con.close()

    regime = classify_enso_regime(oni_val)
    lines: list[str] = [
        f"enso,regime={_escape_tag(regime)} oni_index={oni_val:.2f} {ts_ns}"
    ]

    for st_id, max_prob, peak_p50, peak_p90 in max_probs:
        lines.append(
            f"station,station_id={_escape_tag(st_id)} "
            f"max_flood_prob_15d={float(max_prob):.4f},"
            f"peak_p50_meters={float(peak_p50):.4f},"
            f"peak_p90_meters={float(peak_p90):.4f} {ts_ns}"
        )

    level_by_station = {st_id: (st_name, float(lvl)) for st_id, st_name, lvl in latest_levels}
    for st_id, st_name, alert_th, evac_th in station_meta:
        fields = [
            f"alert_threshold_meters={float(alert_th):.4f}",
            f"evacuation_threshold_meters={float(evac_th):.4f}",
        ]
        if st_id in level_by_station:
            fields.append(f"latest_river_level_meters={level_by_station[st_id][1]:.4f}")
        lines.append(
            f"station,station_id={_escape_tag(st_id)},station_name={_escape_tag(st_name)} "
            f"{','.join(fields)} {ts_ns}"
        )

    pipeline_fields: list[str] = []
    obs_epoch = _to_epoch_seconds(latest_obs_date)
    if obs_epoch is not None:
        pipeline_fields.append(f"last_observation_timestamp_seconds={obs_epoch:.0f}")
    fc_epoch = _to_epoch_seconds(latest_fc_ts)
    if fc_epoch is not None:
        pipeline_fields.append(f"last_forecast_timestamp_seconds={fc_epoch:.0f}")
    if pipeline_fields:
        lines.append(f"enso_pipeline {','.join(pipeline_fields)} {ts_ns}")

    return lines


def push_metrics_to_grafana_cloud(dry_run: bool = False) -> bool:
    url = os.getenv("GRAFANA_CLOUD_INFLUX_URL", "").strip()
    user = os.getenv("GRAFANA_CLOUD_PROM_USER", "").strip()
    token = os.getenv("GRAFANA_CLOUD_API_TOKEN", "").strip()

    lines = build_influx_lines()
    payload = "\n".join(lines) + "\n"

    if dry_run:
        print(payload, end="")
        return True

    if not url or not user or not token:
        logger.info(
            "Grafana Cloud no configurado (faltan GRAFANA_CLOUD_INFLUX_URL / "
            "GRAFANA_CLOUD_PROM_USER / GRAFANA_CLOUD_API_TOKEN); se omite push de métricas."
        )
        return False

    resp = requests.post(
        url,
        headers={"Content-Type": "text/plain; charset=utf-8"},
        data=payload.encode("utf-8"),
        auth=(user, token),
        timeout=20,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(
            f"Grafana Cloud rechazó las métricas (HTTP {resp.status_code}): {resp.text[:300]}"
        )

    logger.success(
        f"Métricas enviadas a Grafana Cloud ({len(lines)} líneas Influx, HTTP {resp.status_code})."
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Envía métricas diarias ENSO-Flood a Grafana Cloud (Influx Line Protocol)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Imprime el payload sin enviarlo a Grafana Cloud.",
    )
    args = parser.parse_args()
    push_metrics_to_grafana_cloud(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
