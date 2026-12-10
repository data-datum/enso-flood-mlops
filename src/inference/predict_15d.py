from datetime import date, datetime

import mlflow
import mlflow.pyfunc
import pandas as pd
import polars as pl
from loguru import logger
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.common.db import get_connection
from src.common.ml_utils import configure_mlflow
from src.common.time_utils import now_ar, today_ar
from src.features.build_features import build_inference_matrix
from src.models.features_config import FEATURE_COLS

MODEL_NAME = "enso_flood_quantile_lgbm"
ALIASES_TO_RUN = ["champion", "shadow"]  # champion es obligatorio; shadow opcional


def run_daily_inference(issued_date: str | None = None) -> pd.DataFrame:
    configure_mlflow()
    client = MlflowClient()
    issued = date.fromisoformat(issued_date) if issued_date else today_ar()

    con = get_connection()
    try:
        n_fc = con.execute(
            "SELECT COUNT(*) FROM forecast_inputs WHERE issued_date = ?", [issued]
        ).fetchall()[0][0]
        if n_fc == 0:
            raise RuntimeError(f"No hay pronóstico de lluvia con issued_date={issued}.")

        fs_df = pl.from_arrow(con.sql("SELECT * FROM feature_store_daily").to_arrow_table())
        inf_pl = build_inference_matrix(con, fs_df, issued_date=issued)

        n_expected = con.execute("SELECT COUNT(*) FROM stations").fetchall()[0][0] * 15
        if inf_pl.is_empty():
            raise ValueError(f"Matriz de inferencia vacía para issued_date={issued}.")
        if len(inf_pl) < n_expected:
            logger.warning(f"Matriz incompleta: {len(inf_pl)} filas de {n_expected} esperadas.")

        inf_pdf = inf_pl.to_pandas()
        X_inf = inf_pdf[FEATURE_COLS].copy()
        # Mantener CAST(forecast_issued_at AS DATE) == issued incluso en corridas nocturnas AR (UTC+3)
        issued_at = datetime.combine(issued, now_ar().time().replace(tzinfo=None, microsecond=0))

        logged_frames: list[pd.DataFrame] = []

        for alias in ALIASES_TO_RUN:
            try:
                mv = client.get_model_version_by_alias(name=MODEL_NAME, alias=alias)
                model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
            except MlflowException as exc:
                if alias == "champion":
                    raise RuntimeError(f"No se pudo cargar @champion: {exc}") from exc
                logger.info(f"Sin modelo @{alias}; se omite.")
                continue

            preds = model.predict(X_inf)
            log_df = pd.DataFrame(
                {
                    "forecast_issued_at": issued_at,
                    "target_date": pd.to_datetime(inf_pdf["target_date"]).dt.date,
                    "station_id": inf_pdf["station_id"],
                    "horizon_day": inf_pdf["horizon_day"].astype(int),
                    "pred_p10": preds["pred_p10"].astype(float),
                    "pred_p50": preds["pred_p50"].astype(float),
                    "pred_p90": preds["pred_p90"].astype(float),
                    "flood_prob": preds["flood_prob"].astype(float),
                    "model_version": str(mv.version),
                    "model_alias": f"@{alias}",
                }
            )

            con.execute("BEGIN")
            try:
                con.execute(
                    "DELETE FROM prediction_logs "
                    "WHERE CAST(forecast_issued_at AS DATE) = ? AND model_alias = ?",
                    [issued, f"@{alias}"],
                )
                con.register("temp_preds", log_df)
                con.execute(
                    """
                    INSERT INTO prediction_logs (
                        forecast_issued_at, target_date, station_id, horizon_day,
                        pred_p10, pred_p50, pred_p90, flood_prob, model_version, model_alias
                    )
                    SELECT forecast_issued_at, target_date, station_id, horizon_day,
                           pred_p10, pred_p50, pred_p90, flood_prob, model_version, model_alias
                    FROM temp_preds
                    """
                )
                con.unregister("temp_preds")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise

            logged_frames.append(log_df)
            logger.info(f"@{alias} v{mv.version}: {len(log_df)} predicciones guardadas.")

        return pd.concat(logged_frames, ignore_index=True)
    finally:
        con.close()


if __name__ == "__main__":
    run_daily_inference()