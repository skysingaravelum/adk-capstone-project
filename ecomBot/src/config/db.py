from contextlib import contextmanager
from typing import Generator
from psycopg2 import pool as pg_pool
from ecomBot.src.config.settings import settings

import logging

log = logging.getLogger(__name__)
_pool: pg_pool.ThreadedConnectionPool | None = None
def execute(sql: str, params=None) -> int:
    """Execute an INSERT/UPDATE/DELETE; return the affected rowcount."""
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.rowcount

@contextmanager
def _get_conn() -> Generator:
    """Lease a connection from the pool; commit on success, rollback on error."""
    pool = _get_pool()
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)

def _get_pool() -> pg_pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = pg_pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=10,
            dsn=settings.pg_dsn,
        )
        log.info("PostgreSQL connection pool created (%s:%s/%s)", settings.pg_host, settings.pg_port, settings.pg_db)
    return _pool