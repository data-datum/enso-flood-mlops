import os
import re
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from loguru import logger

load_dotenv()  # no pisa variables ya definidas (Actions / terminal ganan)

LOCAL_DB_PATH = Path("data/flood_monitor.duckdb")
_VALID_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def get_db_backend() -> str:
    return os.getenv("DB_BACKEND", "local").lower()


def is_motherduck() -> bool:
    return get_db_backend() == "motherduck"


def _md_db_name() -> str:
    db = os.getenv("MOTHERDUCK_DB", "flood_monitor")
    if not _VALID_DB_NAME_RE.match(db):
        raise ValueError(f"Nombre de base MotherDuck inválido: '{db}'")
    return db


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    backend = get_db_backend()

    if backend == "motherduck":
        if not os.getenv("MOTHERDUCK_TOKEN"):
            raise RuntimeError("DB_BACKEND=motherduck pero falta MOTHERDUCK_TOKEN")
        db = _md_db_name()
        logger.info(f"Conectando a MotherDuck (md:{db})")
        return duckdb.connect(f"md:{db}")

    if backend != "local":
        raise ValueError(f"DB_BACKEND inválido: '{backend}' (usar 'local' o 'motherduck')")

    LOCAL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Conectando a DuckDB local ({LOCAL_DB_PATH})")
    return duckdb.connect(str(LOCAL_DB_PATH), read_only=read_only)


def ensure_motherduck_database() -> None:
    if not os.getenv("MOTHERDUCK_TOKEN"):
        raise RuntimeError("Falta MOTHERDUCK_TOKEN")
    db = _md_db_name()
    con = duckdb.connect("md:")
    try:
        con.execute(f"CREATE DATABASE IF NOT EXISTS {db}")
    finally:
        con.close()
