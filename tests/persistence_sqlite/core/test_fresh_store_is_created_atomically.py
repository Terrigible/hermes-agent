"""A new state.db appears whole or not at all, and opening an existing one still takes no write lock."""

import contextlib
import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder


def _objects(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type, name").fetchall()


def test_a_creation_that_dies_midway_leaves_nothing_and_the_next_open_completes_it(tmp_path, monkeypatch):
    path, whole = tmp_path / "a" / "state.db", tmp_path / "b" / "state.db"
    StoreHolder(whole).close()

    def die(*_args):
        raise RuntimeError("killed")

    with monkeypatch.context() as patch:
        patch.setattr(_schema, "_ensure_unique_title_index", die)
        with pytest.raises(RuntimeError, match="killed"):
            StoreHolder(path)
    assert _objects(path) == []

    StoreHolder(path).close()
    assert _objects(path) == _objects(whole)


def test_opening_an_existing_store_does_not_wait_for_a_siblings_write(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    StoreHolder(path).close()
    monkeypatch.setattr(StoreHolder, "_WRITE_PATIENCE_S", 0.0)
    sibling = sqlite3.connect(path, isolation_level=None)
    try:
        sibling.execute("BEGIN IMMEDIATE")
        StoreHolder(path).close()
    finally:
        sibling.close()


def test_a_store_that_cannot_be_opened_gains_no_schema_cache(tmp_path):
    """An open refused by an existing foreign store writes nothing beside it: `hermes import --keep-host`
    promises its undo restores the home byte for byte."""
    path = tmp_path / "state.db"
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    with pytest.raises(sqlite3.OperationalError):
        StoreHolder(db_path=path)
    assert not (tmp_path / "cache").exists()
