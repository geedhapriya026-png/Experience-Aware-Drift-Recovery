"""
Low-level SQLite connection helper for the Landmark Memory Bank.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, List, Optional, Tuple

import config
from database.schema import ALL_TABLES, INDEXES, SCHEMA_VERSION


class Database:
    """
    Thin wrapper around sqlite3 that guarantees the schema exists
    and provides safe execute / fetch helpers.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(config.DATABASE_PATH)
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        return self._conn

    def disconnect(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def connection(self) -> sqlite3.Connection:
        return self.connect()

    def initialize(self) -> None:
        """Create all tables and indexes if they do not already exist."""
        conn = self.connect()
        try:
            for stmt in ALL_TABLES:
                conn.execute(stmt)
            for idx in INDEXES:
                conn.execute(idx)
            # Record schema version
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> sqlite3.Cursor:
        conn = self.connect()
        try:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur
        except sqlite3.Error:
            conn.rollback()
            raise

    def executemany(self, sql: str, seq: List[Tuple[Any, ...]]) -> None:
        conn = self.connect()
        try:
            conn.executemany(sql, seq)
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise

    def fetchone(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        cur = self.connect().execute(sql, params)
        return cur.fetchone()

    def fetchall(self, sql: str, params: Tuple[Any, ...] = ()) -> List[sqlite3.Row]:
        cur = self.connect().execute(sql, params)
        return list(cur.fetchall())

    def table_exists(self, name: str) -> bool:
        row = self.fetchone(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        )
        return row is not None

    def backup(self, destination: Path) -> None:
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = self.connect()
        with sqlite3.connect(str(dest)) as dst:
            src.backup(dst)

    def restore(self, source: Path) -> None:
        src_path = Path(source)
        if not src_path.exists():
            raise FileNotFoundError(f"Backup not found: {src_path}")
        self.disconnect()
        if self.db_path.exists():
            self.db_path.unlink()
        with sqlite3.connect(str(src_path)) as src:
            dst = sqlite3.connect(str(self.db_path))
            src.backup(dst)
            dst.close()
        self.connect()

    def clear_all(self) -> None:
        """Delete all rows but keep schema."""
        conn = self.connect()
        try:
            for table in (
                "recovery_history",
                "learning_history",
                "reliability",
                "landmarks",
                "simulation_runs",
            ):
                conn.execute(f"DELETE FROM {table}")
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise
