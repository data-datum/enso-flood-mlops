import os
import urllib.parse
import urllib.request

from loguru import logger

from src.common.db import get_connection


def classify_enso_regime(oni_index: float) -> str:
    if oni_index >= 1.5:
        return "EL_NINO_STRONG"
    if oni_index >= 0.5:
        return "EL_NINO_MODERATE"
    if oni_index <= -0.5:
        return "LA_NINA"
    return "NEUTRAL"


def send_telegram_message(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.warning("Telegram no configurado; no se envía la notificación.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    # Si el Markdown no parsea (ej. guiones bajos en AR_COR_001), reintenta en texto plano
    for parse_mode in ("Markdown", None):
        payload = {"chat_id": chat_id, "text": text}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        data = urllib.parse.urlencode(payload).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=data, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except Exception as exc:
            logger.warning(f"Telegram falló (parse_mode={parse_mode}): {exc}")
    return False


def evaluate_alerts(issued_date: str | None = None, notify: bool = True) -> list[str]:
    """
    Evalúa alertas ENSO + cotas locales sobre las predicciones @champion.

    issued_date: fecha de emisión a evaluar. Si es None, usa la última disponible
                 en prediction_logs (útil para la API; el pipeline diario pasa hoy).
    notify:      si es False no envía nada a Telegram (la API usa False).
    """
    con = get_connection(read_only=True)
    try:
        if issued_date is None:
            latest = con.sql(
                "SELECT MAX(CAST(forecast_issued_at AS DATE)) FROM prediction_logs"
            ).fetchall()[0][0]
            if latest is None:
                raise RuntimeError("prediction_logs está vacía; no hay nada que evaluar.")
            issued_date = str(latest)

        # 1. Estado macro ENSO más reciente
        oni_rows = con.sql(
            """
            SELECT event_date, CAST(oni_index AS DOUBLE) AS oni_index
            FROM feature_store_daily
            WHERE oni_index IS NOT NULL
            ORDER BY event_date DESC
            LIMIT 1
            """
        ).fetchall()

        oni_val = float(oni_rows[0][1]) if oni_rows else 0.0
        enso_state = classify_enso_regime(oni_val)
        is_el_nino = oni_val >= 0.5

        # 2. Cruzar pronóstico @champion con cotas de alerta/evacuación de cada estación
        stations_df = con.sql("SELECT * FROM stations").df()
        label_col = next(
            (c for c in ["station_name", "name", "location", "river_name"] if c in stations_df.columns),
            "station_id",
        )

        df = con.execute(
            f"""
            SELECT
                p.station_id,
                s.{label_col} AS station_label,
                p.horizon_day,
                p.target_date,
                p.pred_p10,
                p.pred_p50,
                p.pred_p90,
                p.flood_prob,
                CAST(s.alert_threshold_m AS DOUBLE) AS alert_threshold_m,
                CAST(s.evacuation_threshold_m AS DOUBLE) AS evacuation_threshold_m
            FROM prediction_logs p
            INNER JOIN stations s ON p.station_id = s.station_id
            WHERE CAST(p.forecast_issued_at AS DATE) = ?
              AND p.model_alias = '@champion'
            ORDER BY p.station_id, p.horizon_day
            """,
            [issued_date],
        ).df()
    finally:
        con.close()

    if df.empty:
        raise RuntimeError(f"Sin predicciones @champion para issued_date={issued_date}.")

    alerts: list[str] = []
    header = (
        f"*REPORTE HIDROMETEOROLÓGICO 15D ({issued_date})*\n"
        f"• Régimen ENSO: *{enso_state}* (ONI = {oni_val:+.2f} °C)\n"
        f"• Criterio activo: {'Preventivo P90 (El Niño)' if is_el_nino else 'Estándar P50 (Neutral)'}"
    )
    alerts.append(header)

    # En régimen El Niño se vigila P90; en Neutral se vigila P50
    eval_col = "pred_p90" if is_el_nino else "pred_p50"

    for station_id, grp in df.groupby("station_id"):
        st_name = grp["station_label"].iloc[0]
        alert_th = grp["alert_threshold_m"].iloc[0]
        evac_th = grp["evacuation_threshold_m"].iloc[0]

        evac_hits = grp[grp[eval_col] >= evac_th]
        alert_hits = grp[grp[eval_col] >= alert_th]

        if not evac_hits.empty:
            first = evac_hits.iloc[0]
            alerts.append(
                f"🚨 *[EVACUACIÓN] {station_id} ({st_name})*: {eval_col}={first[eval_col]:.2f} m "
                f"(cota={evac_th:.2f} m) proyectado para *{first['target_date']}* "
                f"(h=+{first['horizon_day']}d, prob={first['flood_prob'] * 100:.1f}%)."
            )
        elif not alert_hits.empty:
            first = alert_hits.iloc[0]
            alerts.append(
                f"⚠️ *[ALERTA] {station_id} ({st_name})*: {eval_col}={first[eval_col]:.2f} m "
                f"(cota={alert_th:.2f} m) proyectado para *{first['target_date']}* "
                f"(h=+{first['horizon_day']}d, prob={first['flood_prob'] * 100:.1f}%)."
            )
        else:
            peak = grp.loc[grp[eval_col].idxmax()]
            alerts.append(
                f"✅ *[NORMAL] {station_id} ({st_name})*: pico proyectado {eval_col}={peak[eval_col]:.2f} m "
                f"(cota alerta={alert_th:.2f} m) el {peak['target_date']} (h=+{peak['horizon_day']}d)."
            )

    full_report = "\n".join(alerts)
    if notify:
        logger.info("\n" + full_report)
        if send_telegram_message(full_report):
            logger.success("Notificación enviada por Telegram.")
        else:
            logger.warning("No se pudo enviar la notificación por Telegram.")

    return alerts


if __name__ == "__main__":
    evaluate_alerts()