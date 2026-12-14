"""A failed or interrupted request must never leave the shared connection in a transaction.

Why this file exists: on 2026-12-10 one idle `kairn serve` held an open
transaction for nine days. SQLite could not checkpoint past that snapshot and
the write-ahead log grew to 4.5 GB (sqlite.org/wal.html, section 6,
"checkpoint starvation"). The server keeps ONE aiosqlite connection in
Python's legacy transaction mode: a data-changing statement opens an implicit
BEGIN, and nothing rolled it back when the statement failed or a handler
swallowed the error.

Every case drives the real MCP path in-process (fastmcp.Client on
create_server) against a temporary database and checks the result from a
SECOND connection: a TRUNCATE checkpoint returns (0, 0, 0) only when no
connection still holds an old snapshot.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from pathlib import Path

import pytest
from fastmcp import Client

import kairn
import kairn.core.embeddings as embeddings
import kairn.server as server_module
from kairn.storage.sqlite_store import SQLiteStore

FAST_BUSY_MS = 200


def test_tests_run_against_this_checkout():
    """The editable install in the venv may point at another checkout.

    Without this, every result below could describe different code.
    """
    here = Path(__file__).resolve().parents[1] / "src"
    assert Path(kairn.__file__).resolve().is_relative_to(here), kairn.__file__


# --- harness -----------------------------------------------------------------


class _Captured:
    stores: list[SQLiteStore] = []


@pytest.fixture
def captured(monkeypatch):
    """Record the store the server opens, without changing server code."""
    stores: list[SQLiteStore] = []

    class RecordingStore(SQLiteStore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            stores.append(self)

    monkeypatch.setattr(server_module, "SQLiteStore", RecordingStore)
    holder = _Captured()
    holder.stores = stores
    return holder


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "guard.db"


async def _open(client: Client, captured: _Captured) -> SQLiteStore:
    await client.call_tool("kn_status", {})
    assert len(captured.stores) == 1
    store = captured.stores[0]
    await store.db.execute(f"PRAGMA busy_timeout={FAST_BUSY_MS}")
    return store


def _checkpoint(db_path: Path) -> tuple[int, int, int]:
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        return tuple(conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
    finally:
        conn.close()


def _count(db_path: Path, name: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT count(*) FROM nodes WHERE name = ?", (name,)).fetchone()[0]
    finally:
        conn.close()


def _embedding_is_null(db_path: Path, name: str) -> bool:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT embedding FROM nodes WHERE name = ?", (name,)).fetchone()
        return row is not None and row[0] is None
    finally:
        conn.close()


class _WriteLock:
    """A second connection holding the write lock, like another busy server."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self.conn.execute("BEGIN IMMEDIATE")

    def release(self):
        if self.conn is not None:
            self.conn.execute("ROLLBACK")
            self.conn.close()
            self.conn = None


def _assert_clean(store: SQLiteStore, db_path: Path):
    assert store.db.in_transaction is False, "connection left inside a transaction"
    assert _checkpoint(db_path) == (0, 0, 0), "a snapshot still pins the write log"


# --- case 1: a write that hits a lock timeout --------------------------------


async def test_locked_write_leaves_no_transaction_and_caller_sees_error(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        lock = _WriteLock(db_path)
        try:
            result = await client.call_tool(
                "kn_add", {"name": "lockedwrite", "type": "concept"}, raise_on_error=False
            )
        finally:
            lock.release()
        # case 5: the original error reaches the caller, it is not swallowed
        assert result.is_error, "the failure was hidden from the caller"
        assert "locked" in result.content[0].text.lower(), result.content[0].text
        _assert_clean(store, db_path)


# --- case 2: the swallowed embed-at-write failure ----------------------------


async def test_swallowed_embedding_failure_leaves_no_transaction(captured, db_path, monkeypatch):
    holders: list[_WriteLock] = []

    def embedder_that_meets_a_busy_database(texts):
        # Runs in an executor thread after the node INSERT committed. Another
        # writer takes the lock now, so the following UPDATE times out and the
        # store's `except Exception: log` swallows it (semantic_recall on).
        holders.append(_WriteLock(db_path))
        return [[0.1, 0.2, 0.3] for _ in texts]

    class ReleaseOnEmbedFailure(logging.Handler):
        # The other writer lets go the moment the store logs the swallowed
        # UPDATE failure, so the rest of the tool (route merge) meets a free
        # database, as it would in production. No timer, no race.
        def emit(self, record):
            if "embed-at-write failed" in record.getMessage():
                for holder in holders:
                    holder.release()

    handler = ReleaseOnEmbedFailure()
    store_logger = logging.getLogger("kairn.storage.sqlite_store")
    store_logger.addHandler(handler)

    monkeypatch.setattr(
        embeddings, "embedder_from_config",
        lambda config: (embedder_that_meets_a_busy_database, "test-model"),
    )
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        # A name with no keyword (router keeps words longer than 2 chars), so no
        # route-merge commit follows the swallowed failure and closes the
        # transaction by accident; a quiet server after such a write stays
        # inside the transaction on 335e12a.
        try:
            result = await client.call_tool(
                "kn_add", {"name": "q7", "type": "zz"}, raise_on_error=False
            )
        finally:
            store_logger.removeHandler(handler)
            for holder in holders:
                holder.release()
        assert holders, "the embedder never ran, so this case tested nothing"
        assert _embedding_is_null(db_path, "q7"), "the embed UPDATE did not fail: vacuous"
        assert not result.is_error, "embed failures are fail-open by design"
        _assert_clean(store, db_path)


async def test_failed_kn_log_does_not_block_other_servers(captured, db_path):
    """Case 6b, the measured harm, not only the flag.

    kn_log with an unknown project_id fails a FOREIGN KEY check after the
    statement already took the write lock. Before the guard the idle server
    then blocked every other writer ("database is locked"), the log could not
    be checkpointed, and the server could not see rows other servers wrote.
    """
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        result = await client.call_tool(
            "kn_log", {"project_id": "no-such-project", "action": "x"}, raise_on_error=False
        )
        assert result.is_error and "foreign key" in result.content[0].text.lower()
        other = sqlite3.connect(db_path, isolation_level=None, timeout=0.3)
        try:
            other.execute(
                "INSERT INTO activity_log (id, user_id, activity_type, entity_type, entity_id,"
                " description, created_at) VALUES ('other-server','u','x','x','x','x','2026')"
            )
            assert other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
        finally:
            other.close()
        cur = await store.db.execute("SELECT count(*) FROM activity_log WHERE id='other-server'")
        assert (await cur.fetchone())[0] == 1, "the server still reads an old snapshot"
        await cur.close()


# --- case 3: the swallowed route-merge failure (malformed JSON) --------------


async def test_swallowed_route_merge_failure_leaves_no_transaction(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        await store.db.execute(
            "INSERT INTO routes (keyword, node_ids, confidence) VALUES (?, ?, ?)",
            ("zebraroute", "not json", 0.5),
        )
        await store.db.commit()
        result = await client.call_tool(
            "kn_add", {"name": "zebraroute", "type": "concept"}, raise_on_error=False
        )
        assert not result.is_error, result.content[0].text
        _assert_clean(store, db_path)


# --- case 4: an error raised in the middle of a write ------------------------


def _insert_then(store: SQLiteStore, after):
    original = store.insert_node

    async def insert_node(node):
        if not node["name"].startswith(("fail", "slow", "cancel")):
            return await original(node)
        await store.db.execute(
            "INSERT INTO nodes (id, namespace, type, name, created_at, updated_at) "
            "VALUES (:id, :namespace, :type, :name, :created_at, :updated_at)",
            node,
        )
        await after(node)
        await store.db.commit()
        return node

    store.insert_node = insert_node


async def test_error_mid_write_leaves_no_transaction_and_caller_sees_error(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)

        async def boom(node):
            raise RuntimeError("boom-midwrite")

        _insert_then(store, boom)
        result = await client.call_tool(
            "kn_add", {"name": "failmid", "type": "concept"}, raise_on_error=False
        )
        assert result.is_error and "boom-midwrite" in result.content[0].text
        _assert_clean(store, db_path)
        assert _count(db_path, "failmid") == 0, "a failed write's row was kept"


# --- case 6: every tool, resource and prompt, then a checkpoint --------------


def _value_for(schema: dict):
    kind = schema.get("type")
    if kind == "string" or "anyOf" in schema:
        return "sweep"
    if kind == "integer":
        return 1
    if kind == "number":
        return 0.5
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    if kind == "object":
        return {}
    return "sweep"


async def test_sweep_every_endpoint_leaves_the_log_checkpointable(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        tools = await client.list_tools()
        resources = await client.list_resources()
        prompts = await client.list_prompts()
        assert tools and resources and prompts, "sweep found nothing to call"
        dirty = []
        for tool in tools:
            props = tool.inputSchema.get("properties", {})
            args = {k: _value_for(props[k]) for k in tool.inputSchema.get("required", [])}
            await client.call_tool(tool.name, args, raise_on_error=False)
            if store.db.in_transaction or _checkpoint(db_path) != (0, 0, 0):
                dirty.append(f"tool {tool.name}")
        for resource in resources:
            try:
                await client.read_resource(resource.uri)
            except Exception:
                pass
            if store.db.in_transaction or _checkpoint(db_path) != (0, 0, 0):
                dirty.append(f"resource {resource.uri}")
        for prompt in prompts:
            args = {a.name: "sweep" for a in (prompt.arguments or []) if a.required}
            try:
                await client.get_prompt(prompt.name, args)
            except Exception:
                pass
            if store.db.in_transaction or _checkpoint(db_path) != (0, 0, 0):
                dirty.append(f"prompt {prompt.name}")
        assert not dirty, dirty


# --- case 7: positive control, a good write is kept --------------------------


async def test_good_writes_are_committed_and_visible(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        await _open(client, captured)
        result = await client.call_tool("kn_add", {"name": "keptwrite", "type": "concept"})
        assert not result.is_error
        assert _count(db_path, "keptwrite") == 1
        assert _checkpoint(db_path) == (0, 0, 0)


# --- case 8: overlapping requests must not undo each other -------------------


async def test_overlapping_read_does_not_undo_a_slow_write(captured, db_path):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        witness: list[bool] = []

        async def slow(node):
            witness.append(store.db.in_transaction)
            await asyncio.sleep(0.5)

        _insert_then(store, slow)
        write = asyncio.create_task(
            client.call_tool("kn_add", {"name": "slowwrite", "type": "concept"})
        )
        await asyncio.sleep(0.1)
        await client.call_tool("kn_status", {})
        await write
        assert witness == [True], "the write was not open during the overlap: vacuous"
        assert _count(db_path, "slowwrite") == 1, "an overlapping request undid the write"
        _assert_clean(store, db_path)


async def test_failed_write_rows_are_not_committed_by_an_overlapping_good_write(
    captured, db_path
):
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)

        async def fail_later(node):
            await asyncio.sleep(0.3)
            raise RuntimeError("boom-overlap")

        _insert_then(store, fail_later)
        failing = asyncio.create_task(
            client.call_tool(
                "kn_add", {"name": "failoverlap", "type": "concept"}, raise_on_error=False
            )
        )
        await asyncio.sleep(0.1)
        good = await client.call_tool("kn_add", {"name": "goodoverlap", "type": "concept"})
        bad = await failing
        assert not good.is_error and bad.is_error
        assert _count(db_path, "goodoverlap") == 1
        assert _count(db_path, "failoverlap") == 0, "a failed write's rows were committed"
        _assert_clean(store, db_path)


# --- case 9: a request cancelled in the middle of a write --------------------


async def test_failed_request_with_a_write_still_queued_leaves_no_transaction(captured, db_path):
    # The handler fails while its INSERT still waits in aiosqlite's queue, so
    # in_transaction reads False at the end of the request. The rollback must
    # be queued anyway, after the INSERT.
    async with Client(server_module.create_server(str(db_path))) as client:
        store = await _open(client, captured)
        original = store.insert_node
        pending: list[asyncio.Future] = []

        async def insert_node(node):
            if node["name"] != "queuedwrite":
                return await original(node)
            pending.append(asyncio.ensure_future(store.db.execute(
                "INSERT INTO nodes (id, namespace, type, name, created_at, updated_at) "
                "VALUES (:id, :namespace, :type, :name, :created_at, :updated_at)", node)))
            raise RuntimeError("boom-queued")

        store.insert_node = insert_node
        result = await client.call_tool(
            "kn_add", {"name": "queuedwrite", "type": "concept"}, raise_on_error=False
        )
        assert result.is_error and pending
        await asyncio.gather(*pending, return_exceptions=True)
        _assert_clean(store, db_path)
        assert _count(db_path, "queuedwrite") == 0


def test_server_reused_in_a_second_event_loop_still_serves_overlapping_calls(
    captured, db_path, monkeypatch
):
    def slow_embedder(texts):
        threading.Event().wait(0.2)
        return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr(embeddings, "embedder_from_config", lambda config: (slow_embedder, "m"))
    server = server_module.create_server(str(db_path))

    async def overlap(run: int):
        async with Client(server) as client:
            results = await asyncio.gather(
                client.call_tool("kn_add", {"name": f"loop{run}", "type": "concept"},
                                 raise_on_error=False),
                client.call_tool("kn_status", {}, raise_on_error=False),
            )
            return [r.is_error for r in results]

    assert asyncio.run(overlap(1)) == [False, False]
    assert asyncio.run(overlap(2)) == [False, False], "the request lock broke in a new loop"
