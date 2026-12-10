from datetime import date, timedelta

import polars as pl
from loguru import logger

from src.common.db import get_connection
from src.common.http_utils import get_with_retry
from src.common.time_utils import today_ar
from src.ingestion.contracts import (
    ForecastInputSchema,
    RawObservationSchema,
    validate_and_quarantine,
)
from src.ingestion.fetch_enso import get_current_oni_value
from src.ingestion.fetch_ina import fetch_ina_river_level

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Upsert que NO pisa un nivel de río existente con NULL (ej. si el INA falló)
UPSERT_OBS_SQL = """
    INSERT INTO raw_observations (event_date, station_id, precip_mm, river_level_m, oni_index)
    SELECT event_date, station_id, precip_mm, river_level_m, oni_index FROM tmp_obs
    ON CONFLICT (event_date, station_id) DO UPDATE SET
        precip_mm = EXCLUDED.precip_mm,
        oni_index = EXCLUDED.oni_index,
        river_level_m = COALESCE(EXCLUDED.river_level_m, raw_observations.river_level_m)
"""


def fetch_station_weather(lat: float, lon: float, past_days: int = 3) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum",
        "past_days": past_days,
        "forecast_days": 16,  # Hoy (t) + 15 días futuros (t+1..t+15)
        "timezone": "America/Argentina/Buenos_Aires",
    }
    resp = get_with_retry(OPEN_METEO_URL, params=params, timeout=30.0)
    return resp.json()["daily"]


def run_daily_ingestion(past_days: int = 3) -> None:
    con = get_connection()
    try:
        stations = con.execute(
            "SELECT station_id, ina_station_id, lat, lon FROM stations"
        ).fetchall()
        current_oni = get_current_oni_value()
        today = today_ar()
        start_obs = today - timedelta(days=past_days)

        obs_dfs = []
        fcst_rows = []

        for station_id, ina_station_id, lat, lon in stations:
            daily = fetch_station_weather(lat, lon, past_days=past_days)
            dates = [date.fromisoformat(d) for d in daily["time"]]
            precips = daily["precipitation_sum"]

            weather_obs = []
            for d, p in zip(dates, precips):
                p_val = float(p) if p is not None else 0.0
                if d <= today:
                    weather_obs.append({
                        "event_date": d,
                        "station_id": station_id,
                        "precip_mm": p_val,
                        "oni_index": current_oni,
                    })
                else:
                    fcst_rows.append({
                        "issued_date": today,
                        "target_date": d,
                        "station_id": station_id,
                        "forecast_precip_mm": p_val,
                    })

            df_weather = pl.DataFrame(weather_obs)
            df_river = fetch_ina_river_level(
                ina_station_id=ina_station_id,
                station_id=station_id,
                start_date=start_obs,
                end_date=today,
            )
            df_joined = df_weather.join(
                df_river, on=["event_date", "station_id"], how="left"
            ).select(["event_date", "station_id", "precip_mm", "river_level_m", "oni_index"])
            obs_dfs.append(df_joined)

        if not fcst_rows:
            raise RuntimeError("Open-Meteo no devolvió días futuros de pronóstico.")

        obs_df = validate_and_quarantine(
            pl.concat(obs_dfs), RawObservationSchema, "raw_observations"
        )
        fcst_df = validate_and_quarantine(
            pl.DataFrame(fcst_rows), ForecastInputSchema, "forecast_inputs"
        )

        con.register("tmp_obs", obs_df.to_arrow())
        con.execute(UPSERT_OBS_SQL)
        con.unregister("tmp_obs")

        con.register("tmp_fcst", fcst_df.to_arrow())
        con.execute("""
            INSERT OR REPLACE INTO forecast_inputs
                (issued_date, target_date, station_id, forecast_precip_mm)
            SELECT issued_date, target_date, station_id, forecast_precip_mm FROM tmp_fcst;
        """)
        con.unregister("tmp_fcst")
    finally:
        con.close()

    logger.success(
        f"Ingesta diaria: {len(obs_df)} observaciones y {len(fcst_df)} pronósticos guardados."
    )


if __name__ == "__main__":
    run_daily_ingestion()