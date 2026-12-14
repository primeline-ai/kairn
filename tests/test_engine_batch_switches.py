"""Spec tests for the engine batch (Phases 2-4), written before the code.

Every new behaviour sits behind its own config switch whose default keeps
today's behaviour. The tests describe behaviour only, so the implementation is
free. They must fail on 8f045ed and pass after the change.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastmcp import Client

import kairn
import kairn.core.embeddings as embeddings
import kairn.server as server_module

QUERY = "zebracrossing lantern"


def test_tests_run_against_this_checkout():
    here = Path(__file__).resolve().parents[1] / "src"
    assert Path(kairn.__file__).resolve().is_relative_to(here), kairn.__file__


# --- harness -----------------------------------------------------------------


class Recorder:
    """Fake embedder: one constant direction, records every batch it gets."""

    def __init__(self, slow_for: str | None = None, delay: float = 0.0):
        self.batches: list[list[str]] = []
        self.slow_for = slow_for
        self.delay = delay

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.slow_for and any(self.slow_for == t for t in texts):
            time.sleep(self.delay)
        return [[1.0, 0.0, 0.0] for _ in texts]

    def texts_except(self, query: str) -> list[str]:
        return [t for b in self.batches for t in b if t != query]


def _workspace(tmp_path: Path, **switches) -> Path:
    lines = ["semantic_recall: true", "semantic_recall_floor: 0.0"]
    lines += [f"{k}: {'true' if v else 'false'}" for k, v in switches.items()]
    (tmp_path / "config.yaml").write_text("\n".join(lines) + "\n")
    return tmp_path / "kairn.db"


def _use(monkeypatch, recorder: Recorder):
    monkeypatch.setattr(embeddings, "embedder_from_config", lambda config: (recorder, "test-model"))


def _sql(db: Path, query: str, args=()):
    con = sqlite3.connect(db)
    try:
        rows = con.execute(query, args).fetchall()
        con.commit()
        return rows
    finally:
        con.close()


async def _add(client: Client, name: str, description: str = "") -> str:
    await client.call_tool("kn_add", {"name": name, "type": "concept", "description": description})
    return client_db_node_id(name)


_DB: dict[str, Path] = {}


def client_db_node_id(name: str) -> str:
    rows = _sql(_DB["db"], "SELECT id FROM nodes WHERE name=? AND deleted_at IS NULL", (name,))
    assert rows, f"node {name!r} not found"
    return rows[0][0]


def _strip_vector(db: Path, node_id: str):
    _sql(db, "UPDATE nodes SET embedding=NULL, embedding_model=NULL WHERE id=?", (node_id,))


# --- Phase 2: save the vector a search already computed -----------------------


@pytest.mark.parametrize("switch_on", [True, False])
async def test_search_saves_missing_vector_only_when_switched_on(tmp_path, monkeypatch, switch_on):
    rec = Recorder()
    _use(monkeypatch, rec)
    db = _workspace(tmp_path, semantic_writeback=switch_on) if switch_on else _workspace(tmp_path)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        nid = await _add(client, "zebracrossing lantern note", "a lantern at the zebracrossing")
        _strip_vector(db, nid)
        rec.batches.clear()
        await client.call_tool("kn_recall", {"topic": QUERY})
        first = rec.texts_except(QUERY)
        assert len(first) == 1, "the missing vector is computed once during the search"
        rec.batches.clear()
        await client.call_tool("kn_recall", {"topic": QUERY})
        second = rec.texts_except(QUERY)
    stored = _sql(
        db, "SELECT embedding IS NOT NULL, embedding_model FROM nodes WHERE id=?", (nid,)
    )[0]
    if switch_on:
        assert second == [], "a saved vector is not computed again"
        assert stored == (1, "test-model")
    else:
        assert len(second) == 1, "default: today's behaviour, computed on every search"
        assert stored == (0, None), "default: the read path writes nothing"


async def test_saving_does_not_rewrite_a_current_vector(tmp_path, monkeypatch):
    rec = Recorder()
    _use(monkeypatch, rec)
    db = _workspace(tmp_path, semantic_writeback=True)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        nid = await _add(client, "zebracrossing lantern kept", "already has a vector")
        before = _sql(db, "SELECT embedding, updated_at FROM nodes WHERE id=?", (nid,))[0]
        await client.call_tool("kn_recall", {"topic": QUERY})
    assert _sql(db, "SELECT embedding, updated_at FROM nodes WHERE id=?", (nid,))[0] == before


async def test_failed_save_keeps_results_and_leaves_no_transaction(tmp_path, monkeypatch):
    rec = Recorder()
    _use(monkeypatch, rec)
    db = _workspace(tmp_path, semantic_writeback=True)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        nid = await _add(client, "zebracrossing lantern fails", "save will be refused")
        _strip_vector(db, nid)
        _sql(db, "CREATE TRIGGER refuse_vec BEFORE UPDATE OF embedding ON nodes "
                 "BEGIN SELECT RAISE(ABORT, 'refused'); END")
        r = await client.call_tool("kn_recall", {"topic": QUERY}, raise_on_error=False)
        assert not r.is_error, r.content[0].text
        assert nid[:8] in r.content[0].text or "zebracrossing lantern fails" in r.content[0].text
        other = sqlite3.connect(db, isolation_level=None, timeout=0.5)
        try:
            other.execute(
                "INSERT INTO activity_log (id,user_id,activity_type,entity_type,entity_id,"
                "description,created_at) VALUES ('w2','u','x','x','x','x','2026')"
            )
        finally:
            other.close()


# --- Phase 3: a slow semantic search does not hold up other calls -------------


@pytest.mark.parametrize("switch_on", [True, False])
async def test_slow_search_does_not_block_a_second_call(tmp_path, monkeypatch, switch_on):
    rec = Recorder(slow_for=QUERY, delay=0.6)
    _use(monkeypatch, rec)
    db = _workspace(tmp_path, unlocked_reads=switch_on) if switch_on else _workspace(tmp_path)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        await _add(client, "zebracrossing lantern slow", "x")

        async def timed(name, args):
            t = time.perf_counter()
            await client.call_tool(name, args, raise_on_error=False)
            return time.perf_counter() - t

        search = asyncio.create_task(timed("kn_recall", {"topic": QUERY}))
        await asyncio.sleep(0.05)
        add_s = await timed("kn_add", {"name": "unrelated quick write", "type": "concept"})
        search_s = await search
    assert search_s >= 0.6
    if switch_on:
        assert add_s < 0.3, f"second call waited {add_s:.2f}s behind the search"
    else:
        assert add_s >= 0.4, "default keeps today's whole-request lock"


# --- Phase 4.1: reads stop counting as use ------------------------------------


@pytest.mark.parametrize("switch_on", [False, True])
async def test_reads_count_as_use_only_by_default(tmp_path, monkeypatch, switch_on):
    _use(monkeypatch, Recorder())
    db = _workspace(tmp_path, count_reads_as_use=False) if not switch_on else _workspace(tmp_path)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        await client.call_tool("kn_learn", {"content": "zebracrossing lantern experience only",
                                            "type": "pattern", "confidence": "medium",
                                            "with_candidates": False})
        exp_id = _sql(db, "SELECT id FROM experiences WHERE content LIKE '%zebracrossing%'")[0][0]
        start = _sql(db, "SELECT access_count FROM experiences WHERE id=?", (exp_id,))[0][0]
        for _ in range(3):
            await client.call_tool("kn_recall", {"topic": QUERY})
    end = _sql(db, "SELECT access_count FROM experiences WHERE id=?", (exp_id,))[0][0]
    if switch_on:
        assert end > start, "default: reads raise the use count (today's behaviour)"
    else:
        assert end == start, "switched off: reads leave the use count alone"


# --- Phase 4.2: automatic related links behind a switch -----------------------


@pytest.mark.parametrize("auto_link", [True, False])
async def test_auto_links_follow_the_switch(tmp_path, monkeypatch, auto_link):
    _use(monkeypatch, Recorder())
    db = _workspace(tmp_path) if auto_link else _workspace(tmp_path, auto_link=False)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        await _add(client, "zebracrossing lantern alpha", "shared words here")
        await _add(client, "zebracrossing lantern beta", "shared words here")
    links = _sql(db, "SELECT count(*) FROM edges WHERE type='auto_related'")[0][0]
    if auto_link:
        assert links >= 1, "default keeps automatic links"
    else:
        assert links == 0


# --- Phase 4.3: kairn learn --no-candidates -----------------------------------


_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _env():
    """This checkout's source first, without KAIRN_* settings leaking in from the shell."""
    import os

    env = {k: v for k, v in os.environ.items() if k not in ("KAIRN_WORKSPACE", "KAIRN_LOG_LEVEL")}
    env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _cli(*args):
    r = subprocess.run([sys.executable, "-m", "kairn.cli", *args], capture_output=True, text=True,
                       env=_env())
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("flag", [False, True])
def test_cli_learn_can_skip_the_candidate_search(tmp_path, flag):
    ws = tmp_path / "ws"
    ws.mkdir()
    subprocess.run(
        [sys.executable, "-m", "kairn.cli", "init", str(ws)],
        check=True,
        capture_output=True,
        env=_env(),
    )
    _cli("learn", str(ws), "--content", "zebracrossing lantern first", "--type", "pattern")
    extra = ["--no-candidates"] if flag else []
    out = _cli(
        "learn", str(ws), "--content", "zebracrossing lantern second", "--type", "pattern", *extra
    )
    if flag:
        assert "candidates" not in out
    else:
        assert "candidates" in out, "default keeps today's candidate search"


# --- Phase 4.4: kn_judge accepts 'verb' as a name for 'relation' --------------


async def test_kn_judge_accepts_verb_with_the_same_meaning(tmp_path, monkeypatch):
    _use(monkeypatch, Recorder())
    db = _workspace(tmp_path)
    _DB["db"] = db
    async with Client(server_module.create_server(str(db))) as client:
        a = await _add(client, "judge source node")
        b = await _add(client, "judge target node")
        ok = await client.call_tool("kn_judge", {"source_id": a, "target_id": b, "verb": "related"},
                                    raise_on_error=False)
        assert not ok.is_error, ok.content[0].text
        assert "error" not in json.loads(ok.content[0].text)
        both = await client.call_tool(
            "kn_judge",
            {"source_id": a, "target_id": b, "verb": "related", "relation": "supersedes"},
            raise_on_error=False,
        )
        assert both.is_error or "error" in json.loads(both.content[0].text)
    assert _sql(db, "SELECT count(*) FROM edges WHERE type='related'")[0][0] == 1


# --- Review finding: bookkeeping writes on a read must never fail the read ----


async def test_failed_use_count_update_does_not_fail_the_search(tmp_path, monkeypatch):
    """With unlocked reads a busy writer can make touch_accessed time out.

    The search must still return its results; the missed use count is logged.
    """
    from kairn.core.experience import ExperienceEngine

    _use(monkeypatch, Recorder())
    db = _workspace(tmp_path, unlocked_reads=True)
    _DB["db"] = db

    async def busy(self, exp_ids):
        raise sqlite3.OperationalError("database is locked")

    async with Client(server_module.create_server(str(db))) as client:
        await client.call_tool("kn_learn", {"content": "zebracrossing lantern experience busy",
                                            "type": "pattern", "confidence": "medium",
                                            "with_candidates": False})
        monkeypatch.setattr(ExperienceEngine, "touch_accessed", busy)
        r = await client.call_tool("kn_recall", {"topic": QUERY}, raise_on_error=False)
        assert not r.is_error, r.content[0].text
        assert "zebracrossing lantern experience busy" in r.content[0].text
