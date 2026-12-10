import time

import httpx
from loguru import logger

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def get_with_retry(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: float = 30.0,
    max_attempts: int = 4,
    backoff_base: float = 2.0,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """Ejecuta un GET HTTP con reintentos exponenciales ante timeouts, errores de red o 429/5xx."""
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            if client is not None:
                resp = client.get(url, params=params, headers=headers, timeout=timeout)
            else:
                resp = httpx.get(url, params=params, headers=headers, timeout=timeout)

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                wait_s = backoff_base ** attempt
                logger.warning(
                    f"HTTP {resp.status_code} en {url} (intento {attempt}/{max_attempts}); "
                    f"reintentando en {wait_s:.1f}s..."
                )
                time.sleep(wait_s)
                continue

            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            wait_s = backoff_base ** attempt
            logger.warning(
                f"{type(exc).__name__} en {url} (intento {attempt}/{max_attempts}): {exc}; "
                f"reintentando en {wait_s:.1f}s..."
            )
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc
