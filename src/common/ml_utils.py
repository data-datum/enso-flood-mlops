import os

import mlflow
from dotenv import load_dotenv
from loguru import logger

load_dotenv()


def configure_mlflow() -> str:
    """Configura MLflow: sqlite local por defecto o URI remota (ej. DagsHub)."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db").strip()
    if "dagshub.com" in uri:
        if not os.getenv("MLFLOW_TRACKING_USERNAME") or not os.getenv("MLFLOW_TRACKING_PASSWORD"):
            raise RuntimeError(
                "MLFLOW_TRACKING_URI apunta a DagsHub pero faltan "
                "MLFLOW_TRACKING_USERNAME y/o MLFLOW_TRACKING_PASSWORD."
            )

    mlflow.set_tracking_uri(uri)
    logger.info(f"MLflow tracking URI configurado: {uri}")
    return uri
