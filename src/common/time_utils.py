from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

AR_TZ_NAME = "America/Argentina/Buenos_Aires"


def get_ar_tz():
    """Devuelve la zona horaria de Argentina (con fallback fijo UTC-3 si falta tzdata)."""
    try:
        return ZoneInfo(AR_TZ_NAME)
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=-3))


def now_ar() -> datetime:
    """Fecha y hora actual en America/Argentina/Buenos_Aires."""
    return datetime.now(get_ar_tz())


def today_ar() -> date:
    """Fecha calendario actual en America/Argentina/Buenos_Aires."""
    return now_ar().date()
