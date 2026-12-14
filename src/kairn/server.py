"""FastMCP server — Gate 3: 18 tools, 3 resources, 2 prompts."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from pydantic import Field

from kairn.config import Config
from kairn.core.experience import ExperienceEngine
from kairn.core.graph import GraphEngine
from kairn.core.ideas import IdeaEngine
from kairn.core.intelligence import IntelligenceLayer, _reported_relevance
from kairn.core.memory import ProjectMemory
from kairn.core.router import ContextRouter
from kairn.diagnostic import run_checks
from kairn.events.bus import EventBus
from kairn.relevance import RELEVANCE_KIND_RECENCY
from kairn.storage.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, default=str)


def _validate_experience_min_match(value: object) -> float:
    """Range-check the ``experience_min_match`` config key, loudly.

    The key is a bm25 match-strength FRACTION in [0.0, 1.0]. Out of range it
    becomes a floor no score can ever clear, so recall comes back EMPTY - and
    an empty result set is answer-shaped. "Nothing matched your query" and
    "your configuration is broken" are different statements and must not
    arrive looking identical, so this raises instead of clamping or defaulting.

    Placed at the config-to-engine boundary because that is where the value
    crosses from user input into the engine. `Config.load` and the
    `IntelligenceLayer` constructor would each be a stronger home (they would
    also cover a future third reader); both live in modules outside this
    change's scope, so the check sits at every site that reads the key today
    and the `test_f7_*` census is what keeps a new site from bypassing it.
    """
    try:
        floor = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"experience_min_match must be a number in [0.0, 1.0], got {value!r}"
        ) from exc
    # NaN and +-inf fail this comparison too, which is the intent.
    if not 0.0 <= floor <= 1.0:
        raise ValueError(
            f"experience_min_match must be a fraction in [0.0, 1.0], got {floor!r}. "
            "It is a match-strength floor, NOT a percentage. The quantity it gates "
            "is bm25 saturated into [0, 1) and scaled by term coverage, so it never "
            "reaches 1.0 and any value above 1.0 is above every attainable score - "
            "recall would silently return nothing at all. The reachable range also "
            "grows with the store: measured against a row's own exact content, "
            "match strength is ~0.000 on a one-row store, ~0.65 at five rows, "
            "~0.76 at ten and ~0.92 at a thousand. Try 0.65 on a store of any "
            "real size (it rejects a one-word question and passes a two-word "
            "one), or 0.0 to switch the floor off."
        )
    return floor


class _TransactionGuard(Middleware):
    _READ_TOOLS = frozenset(
        {
            "kn_context",
            "kn_crossref",
            "kn_doctor",
            "kn_ideas",
            "kn_memories",
            "kn_query",
            "kn_recall",
            "kn_related",
            "kn_status",
        }
    )

    def __init__(
        self,
        state: dict[str, Any],
        unlocked_read_store: Callable[[], Awaitable[SQLiteStore | None]],
    ) -> None:
        self._state = state
        self._unlocked_read_store = unlocked_read_store
        self._request_lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None

    async def on_request(self, context: MiddlewareContext, call_next: CallNext) -> Any:
        if context.method == "tools/call":
            params = getattr(context.message, "params", context.message)
            if getattr(params, "name", None) in self._READ_TOOLS:
                store = await self._unlocked_read_store()
                if store is not None:
                    # Reads can log access, update counters, or save embeddings.
                    # Their cleanup must never roll back the shared writer connection.
                    async with store.isolated_connection():
                        return await self._run_and_cleanup(context, call_next)

        loop = asyncio.get_running_loop()
        if self._request_lock is None or self._request_lock[0] is not loop:
            self._request_lock = (loop, asyncio.Lock())
        async with self._request_lock[1]:
            return await self._run_and_cleanup(context, call_next)

    async def _run_and_cleanup(self, context: MiddlewareContext, call_next: CallNext) -> Any:
        completed = False
        try:
            result = await call_next(context)
            completed = True
            return result
        finally:
            store = self._state.get("store")
            if store is not None:
                in_transaction = False
                try:
                    with anyio.CancelScope(shield=True):
                        if not completed:
                            # Let already scheduled writes reach the SQLite queue first.
                            await asyncio.sleep(0)
                        db = store.db
                        try:
                            in_transaction = db.in_transaction
                        finally:
                            if not completed or in_transaction:
                                await db.rollback()
                except Exception:
                    logger.warning("Transaction cleanup failed after request", exc_info=True)
                else:
                    if in_transaction:
                        try:
                            params = getattr(context.message, "params", context.message)
                            name = getattr(params, "name", None) or getattr(params, "uri", None)
                            request = name or context.method
                        except Exception:
                            request = "<unknown>"
                        logger.warning("Ran transaction rollback after request %s", request)


def create_server(db_path: str) -> FastMCP:
    """Create the FastMCP server: 22 tools.

    5 graph + kn_judge + kn_doctor + 3 project + 4 experience + 2 ideas
    + 6 intelligence (kn_learn included, with candidates).
    """
    state: dict[str, Any] = {}
    # _lock protects lazy init and teardown. A separate request lock covers
    # handlers and rollback on the shared connection so the next request
    # cannot commit a failed request's rows (transaction guard cases 1-4 and 8b).
    _lock = asyncio.Lock()

    @asynccontextmanager
    async def _lifespan(server: FastMCP) -> AsyncIterator[dict[str, Any]]:
        """Close the lazily-opened store when the server run ends.

        The aiosqlite connection owns a non-daemon worker thread; without
        this close, any process that ran a tool hangs at interpreter
        shutdown waiting on that thread. State is cleared so a later run
        on the same server object re-initializes cleanly; deliberately,
        that also resets the ``init_failed`` marker, so a failed init is
        retried on the next run instead of pinning the server object to
        the failure. The yielded dict is an unused placeholder required
        by the lifespan protocol - ``state`` is the real per-run state.

        Constraint: fastmcp runs this lifespan once per process for the
        stdio and HTTP transports, but per client connection for the
        in-memory transport, where teardown fires when the first
        connected session exits. Concurrent in-memory sessions on one
        server object are therefore not supported.
        """
        try:
            yield {}
        finally:
            async with _lock:
                store = state.get("store")
                state.clear()
                if store is not None:
                    await store.close()

    db = Path(db_path)

    async def _init(config: Config | None = None) -> dict[str, Any]:
        async with _lock:
            if "init_failed" in state:
                raise RuntimeError(f"Kairn init previously failed for {db_path}")
            if "graph" not in state:
                from kairn.core.embeddings import embedder_from_config

                config = config if config is not None else Config.load(db.parent)
                # Fail loud BEFORE the store is opened: an out-of-range
                # floor used to empty every recall silently.
                experience_min_match = _validate_experience_min_match(
                    config.experience_min_match
                )
                embedder, embedder_model = embedder_from_config(config)
                try:
                    store = SQLiteStore(
                        db, embedder=embedder, embedder_model=embedder_model
                    )
                    await store.initialize()
                except Exception as e:
                    state["init_failed"] = True
                    logger.error("Failed to initialize database: %s", e)
                    raise RuntimeError(f"Kairn init failed: {db_path}") from e
                bus = EventBus()
                state["store"] = store
                state["bus"] = bus
                graph = GraphEngine(store, bus, auto_link=config.auto_link)
                router = ContextRouter(store, bus)
                memory = ProjectMemory(store, bus)
                experience = ExperienceEngine(store, bus)
                ideas = IdeaEngine(store, bus)
                state["graph"] = graph
                state["router"] = router
                state["memory"] = memory
                state["experience"] = experience
                state["ideas"] = ideas
                state["intel"] = IntelligenceLayer(
                    store=store,
                    event_bus=bus,
                    graph=graph,
                    router=router,
                    memory=memory,
                    experience=experience,
                    ideas=ideas,
                    embedder=embedder,
                    embedder_model=embedder_model,
                    semantic_recall=config.semantic_recall,
                    semantic_floor=config.semantic_recall_floor,
                    experience_min_match=experience_min_match,
                    semantic_top_n=config.semantic_recall_top_n,
                    semantic_writeback=config.semantic_writeback,
                    count_reads_as_use=config.count_reads_as_use,
                )
                state["config"] = config
        return state

    async def _unlocked_read_store() -> SQLiteStore | None:
        config = state.get("config") or Config.load(db.parent)
        # SQLite gives each connection to :memory: its own database.
        if not config.unlocked_reads or db == Path(":memory:"):
            return None
        return (await _init(config))["store"]

    mcp = FastMCP(
        "kairn",
        version="0.3.2",
        lifespan=_lifespan,
        middleware=[_TransactionGuard(state, _unlocked_read_store)],
    )

    @mcp.tool()
    async def kn_add(
        name: Annotated[str, Field(description="Node name")],
        type: Annotated[
            str,
            Field(
                description="Node type (concept, pattern, etc.)",
            ),
        ],
        namespace: Annotated[
            str,
            Field(
                description="Namespace",
            ),
        ] = "knowledge",
        description: Annotated[
            str | None,
            Field(
                description="Node description",
            ),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(
                description="Tags for categorization",
            ),
        ] = None,
    ) -> str:
        """Add node to knowledge graph. Auto-links via FTS5."""
        if not name or not name.strip():
            return _json({"_v": "1.0", "error": "name is required"})
        if not type or not type.strip():
            return _json({"_v": "1.0", "error": "type is required"})

        s = await _init()
        node = await s["graph"].add_node(
            name=name.strip(),
            type=type.strip(),
            namespace=namespace,
            description=description,
            tags=tags,
        )
        await s["router"].update_routes_for_node(
            node.id,
            node.name,
            node.description,
        )
        result = node.to_response(detail="full")
        result["_v"] = "1.0"
        return _json(result)

    @mcp.tool()
    async def kn_connect(
        source_id: Annotated[str, Field(description="Source node ID")],
        target_id: Annotated[str, Field(description="Target node ID")],
        edge_type: Annotated[str, Field(description="Relationship type")],
        weight: Annotated[
            float,
            Field(
                description="Edge weight 0.0-1.0",
                ge=0.0,
                le=1.0,
            ),
        ] = 1.0,
        created_by: Annotated[
            str | None,
            Field(description="Who/what created this edge (for provenance)"),
        ] = "kn_connect",
    ) -> str:
        """Create typed, weighted edge between nodes."""
        if not source_id or not source_id.strip():
            return _json({"_v": "1.0", "error": "source_id is required"})
        if not target_id or not target_id.strip():
            return _json({"_v": "1.0", "error": "target_id is required"})
        if not edge_type or not edge_type.strip():
            return _json({"_v": "1.0", "error": "edge_type is required"})

        s = await _init()
        try:
            edge = await s["graph"].connect(
                source_id,
                target_id,
                edge_type,
                weight=weight,
                created_by=created_by,
            )
            result = edge.to_storage()
            result["_v"] = "1.0"
            return _json(result)
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

    @mcp.tool()
    async def kn_judge(
        source_id: Annotated[str, Field(description="Source node ID")],
        target_id: Annotated[str, Field(description="Target node ID")],
        relation: Annotated[
            str | None,
            Field(
                description="One of the 5 canonical verbs: "
                "conflicts_with, supersedes, compatible, scoped, related",
            ),
        ] = None,
        reason: Annotated[
            str | None,
            Field(
                description="Optional rationale stored in edge.properties.reason",
            ),
        ] = None,
        confidence: Annotated[
            float,
            Field(
                description="Confidence 0.0-1.0; persisted as edge.weight",
                ge=0.0,
                le=1.0,
            ),
        ] = 1.0,
        verb: Annotated[str | None, Field(description="Alias for relation")] = None,
    ) -> str:
        """Record a typed relationship judgment between two nodes.

        Strict-mode wrapper around kn_connect: only the 5 canonical
        relation verbs (conflicts_with, supersedes, compatible, scoped,
        related) are accepted. Use after kn_learn returns a non-empty
        candidates[] list to assert how the new node relates to an
        existing one. For legacy or system-generated edges, use
        kn_connect (lax mode).
        """
        if not source_id or not source_id.strip():
            return _json({"_v": "1.0", "error": "source_id is required"})
        if not target_id or not target_id.strip():
            return _json({"_v": "1.0", "error": "target_id is required"})
        # Normalize to lowercase to match CLI behavior (click.Choice
        # uses case_sensitive=False). Without this, kn_judge(relation="Compatible")
        # would error while `kairn judge --relation Compatible` would succeed.
        relation = relation.strip().lower() if relation is not None else None
        verb = verb.strip().lower() if verb is not None else None
        if relation is not None and verb is not None and relation != verb:
            return _json({"_v": "1.0", "error": "relation and verb must agree"})
        relation = relation if relation is not None else verb
        if not relation:
            return _json({"_v": "1.0", "error": "relation is required"})

        s = await _init()
        properties = {"reason": reason} if reason else None
        try:
            edge = await s["graph"].connect(
                source_id,
                target_id,
                relation,
                weight=confidence,
                properties=properties,
                created_by="kn_judge",
                strict_relation=True,
            )
            result = edge.to_storage()
            result["_v"] = "1.0"
            return _json(result)
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})
        except sqlite3.IntegrityError:
            # Composite PK violation: (source_id, target_id, relation)
            # already exists. Surface as error envelope rather than tool
            # exception. Use a fixed-shape message (no raw SQLite text)
            # to avoid leaking column names; the caller has the triple
            # it submitted and can disconnect-then-rejudge if needed.
            return _json(
                {
                    "_v": "1.0",
                    "error": (
                        f"duplicate judgment edge: "
                        f"({source_id}, {target_id}, {relation}) already exists"
                    ),
                }
            )

    @mcp.tool()
    async def kn_query(
        text: Annotated[
            str | None,
            Field(
                description="Full-text search query",
            ),
        ] = None,
        namespace: Annotated[
            str | None,
            Field(
                description="Filter by namespace",
            ),
        ] = None,
        node_type: Annotated[
            str | None,
            Field(
                description="Filter by type",
            ),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(
                description="Filter by tags",
            ),
        ] = None,
        detail: Annotated[
            str,
            Field(
                description="summary or full",
            ),
        ] = "summary",
        limit: Annotated[
            int,
            Field(
                description="Max results",
                ge=1,
                le=50,
            ),
        ] = 10,
        offset: Annotated[
            int,
            Field(
                description="Pagination offset",
                ge=0,
            ),
        ] = 0,
    ) -> str:
        """Search nodes by text, type, tags, or namespace."""
        s = await _init()
        nodes = await s["graph"].query(
            text=text,
            namespace=namespace,
            node_type=node_type,
            tags=tags,
            limit=limit,
            offset=offset,
        )
        # namespace travels on every node/experience shape so downstream
        # namespace-based access filters can enforce uniformly - to_response's
        # summary projection omits it, so inject it (matches kn_related /
        # intelligence recall/context/crossref).
        items = []
        for n in nodes:
            item = n.to_response(detail=detail)
            item.setdefault("namespace", n.namespace)
            items.append(item)
        return _json(
            {
                "_v": "1.0",
                "count": len(items),
                "nodes": items,
            }
        )

    @mcp.tool()
    async def kn_remove(
        node_id: Annotated[
            str | None,
            Field(
                description="Node ID to remove",
            ),
        ] = None,
        source_id: Annotated[
            str | None,
            Field(
                description="Edge source ID",
            ),
        ] = None,
        target_id: Annotated[
            str | None,
            Field(
                description="Edge target ID",
            ),
        ] = None,
        edge_type: Annotated[
            str | None,
            Field(
                description="Edge type",
            ),
        ] = None,
    ) -> str:
        """Soft-delete node or edge. Supports undo."""
        s = await _init()

        if node_id and node_id.strip():
            ok = await s["graph"].remove_node(node_id)
            if ok:
                return _json(
                    {
                        "_v": "1.0",
                        "removed": "node",
                        "id": node_id,
                    }
                )
            return _json(
                {
                    "_v": "1.0",
                    "error": f"Node not found: {node_id}",
                }
            )

        if source_id and target_id and edge_type:
            ok = await s["graph"].disconnect(
                source_id,
                target_id,
                edge_type,
            )
            if ok:
                return _json(
                    {
                        "_v": "1.0",
                        "removed": "edge",
                        "source_id": source_id,
                        "target_id": target_id,
                    }
                )
            return _json({"_v": "1.0", "error": "Edge not found"})

        return _json(
            {
                "_v": "1.0",
                "error": "Provide node_id or (source_id + target_id + edge_type)",
            }
        )

    @mcp.tool()
    async def kn_status() -> str:
        """Graph stats, health, and system overview."""
        s = await _init()
        stats = await s["graph"].stats()
        stats["_v"] = "1.0"
        return _json(stats)

    # ── Project Memory tools (3) ───────────────────────────────

    @mcp.tool()
    async def kn_project(
        name: Annotated[str, Field(description="Project name")],
        project_id: Annotated[
            str | None,
            Field(description="Project ID (omit to create new)"),
        ] = None,
        phase: Annotated[
            str | None,
            Field(description="Phase: planning|active|paused|done"),
        ] = None,
        goals: Annotated[
            list[str] | None,
            Field(description="Project goals"),
        ] = None,
        stakeholders: Annotated[
            list[str] | None,
            Field(description="Stakeholders"),
        ] = None,
        success_metrics: Annotated[
            list[str] | None,
            Field(description="Success metrics / KPIs"),
        ] = None,
    ) -> str:
        """Create or update project (upsert)."""
        if not name or not name.strip():
            return _json({"_v": "1.0", "error": "name is required"})

        s = await _init()
        mem = s["memory"]

        if project_id:
            # Update existing
            updates: dict[str, Any] = {"name": name.strip()}
            if phase is not None:
                updates["phase"] = phase
            if goals is not None:
                updates["goals"] = goals
            if stakeholders is not None:
                updates["stakeholders"] = stakeholders
            if success_metrics is not None:
                updates["success_metrics"] = success_metrics
            try:
                project = await mem.update_project(project_id, **updates)
            except ValueError as e:
                return _json({"_v": "1.0", "error": str(e)})
            if not project:
                return _json({"_v": "1.0", "error": f"Project not found: {project_id}"})
        else:
            # Create new — phase always starts at "planning"
            if phase is not None:
                return _json(
                    {
                        "_v": "1.0",
                        "error": "phase cannot be set on create (starts at planning)",
                    }
                )
            try:
                project = await mem.create_project(
                    name=name.strip(),
                    goals=goals,
                    stakeholders=stakeholders,
                    success_metrics=success_metrics,
                )
            except ValueError as e:
                return _json({"_v": "1.0", "error": str(e)})

        result = {
            "_v": "1.0",
            "id": project.id,
            "name": project.name,
            "phase": project.phase,
            "active": project.active,
            "goals": project.goals,
        }
        return _json(result)

    @mcp.tool()
    async def kn_projects(
        active_only: Annotated[
            bool,
            Field(description="Only show active projects"),
        ] = False,
        set_active: Annotated[
            str | None,
            Field(description="Project ID to set as active"),
        ] = None,
    ) -> str:
        """List projects and switch active."""
        s = await _init()
        mem = s["memory"]

        if set_active:
            ok = await mem.set_active_project(set_active)
            if not ok:
                return _json({"_v": "1.0", "error": f"Project not found: {set_active}"})

        projects = await mem.list_projects(active_only=active_only)
        items = [
            {
                "id": p.id,
                "name": p.name,
                "phase": p.phase,
                "active": p.active,
            }
            for p in projects
        ]
        return _json({"_v": "1.0", "count": len(items), "projects": items})

    @mcp.tool()
    async def kn_log(
        project_id: Annotated[str, Field(description="Project ID")],
        action: Annotated[str, Field(description="What was done or what failed")],
        type: Annotated[
            str,
            Field(description="progress or failure"),
        ] = "progress",
        result: Annotated[
            str | None,
            Field(description="Outcome or error message"),
        ] = None,
        next_step: Annotated[
            str | None,
            Field(description="Recommended next step"),
        ] = None,
    ) -> str:
        """Log progress or failure entry."""
        if not project_id or not project_id.strip():
            return _json({"_v": "1.0", "error": "project_id is required"})
        if not action or not action.strip():
            return _json({"_v": "1.0", "error": "action is required"})

        s = await _init()
        mem = s["memory"]

        if type == "failure":
            entry = await mem.log_failure(
                project_id=project_id,
                action=action,
                result=result,
                next_step=next_step,
            )
        else:
            entry = await mem.log_progress(
                project_id=project_id,
                action=action,
                result=result,
                next_step=next_step,
            )

        return _json(
            {
                "_v": "1.0",
                "id": entry.id,
                "project_id": entry.project_id,
                "type": entry.type,
                "action": entry.action,
            }
        )

    # ── Experience Memory tools (5) ──────────────────────────

    @mcp.tool()
    async def kn_save(
        content: Annotated[str, Field(description="What was learned/discovered")],
        type: Annotated[
            str,
            Field(description="solution|pattern|decision|workaround|gotcha|preference"),
        ],
        context: Annotated[
            str | None,
            Field(description="Situation when this was learned"),
        ] = None,
        confidence: Annotated[
            str,
            Field(description="high|medium|low — affects decay rate"),
        ] = "high",
        tags: Annotated[
            list[str] | None,
            Field(description="Tags for categorization"),
        ] = None,
    ) -> str:
        """Save experience with configurable decay."""
        if not content or not content.strip():
            return _json({"_v": "1.0", "error": "content is required"})

        s = await _init()
        try:
            exp = await s["experience"].save(
                content=content.strip(),
                type=type,
                context=context,
                confidence=confidence,
                tags=tags,
            )
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

        return _json(
            {
                "_v": "1.0",
                "id": exp.id,
                "type": exp.type,
                "confidence": exp.confidence,
                "decay_rate": round(exp.decay_rate, 6),
                "score": exp.score,
            }
        )

    @mcp.tool()
    async def kn_preference(
        content: Annotated[
            str,
            Field(
                description="The user preference as ONE explicit, standalone "
                "sentence (e.g. 'User prefers Adobe Premiere Pro tutorials "
                "focused on advanced settings'). You, the calling model, are "
                "the extractor: state the preference explicitly rather than "
                "pasting the raw conversation."
            ),
        ],
        context: Annotated[
            str | None,
            Field(description="Situation in which the preference was stated"),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Tags for categorization (subject of the preference)"),
        ] = None,
        namespace: Annotated[
            str,
            Field(
                description="Namespace for multi-tenant isolation "
                "(default 'knowledge')",
            ),
        ] = "knowledge",
    ) -> str:
        """Capture a stated user preference at utterance time.

        The dedicated write path for preferences: stores a `preference`-type
        experience with the longest half-life of any type (durable by
        default). Call it the moment a preference is expressed - the host
        model hearing the preference is the extraction step; Kairn's server
        stays deterministic and never runs an LLM.
        """
        if not content or not content.strip():
            return _json({"_v": "1.0", "error": "content is required"})

        s = await _init()
        try:
            exp = await s["experience"].save(
                content=content.strip(),
                type="preference",
                context=context,
                confidence="high",
                tags=tags,
                namespace=namespace,
            )
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

        return _json(
            {
                "_v": "1.0",
                "id": exp.id,
                "type": exp.type,
                "confidence": exp.confidence,
                "decay_rate": round(exp.decay_rate, 6),
                "score": exp.score,
            }
        )

    @mcp.tool()
    async def kn_memories(
        text: Annotated[
            str | None,
            Field(description="Full-text search query"),
        ] = None,
        type: Annotated[
            str | None,
            Field(description="Filter by experience type"),
        ] = None,
        min_relevance: Annotated[
            float,
            Field(
                description=(
                    "Minimum RECENCY 0.0-1.0 (time-decay), not match quality. "
                    "A high value returns only recent experiences, however "
                    "poorly they match the query. It gates on age ALONE, while "
                    "the reported `relevance` is match-aware, so a returned row "
                    "can read below this floor - see `relevance_kind`."
                ),
                ge=0.0,
                le=1.0,
            ),
        ] = 0.0,
        limit: Annotated[
            int,
            Field(description="Max results", ge=1, le=50),
        ] = 10,
        offset: Annotated[
            int,
            Field(description="Pagination offset", ge=0),
        ] = 0,
    ) -> str:
        """Experience search. Filters on time-decay, reports match-aware relevance."""
        s = await _init()
        # The abstention floor is a WORKSPACE policy, so it applies here too.
        # Forwarding it at recall/crossref/context but not here was the same
        # N-1-of-N shape as the missing constructor: kn_recall abstained while
        # kn_memories flooded, on one store, for one query. Default 0.0 leaves
        # this path byte-identical.
        experiences = await s["experience"].search(
            text=text,
            exp_type=type,
            min_relevance=min_relevance,
            min_match=s["intel"].experience_min_match,
            limit=limit,
            offset=offset,
        )
        # ONE scale for one search. `_reported_relevance` returns the
        # match-aware composite the recall computed when the query had text,
        # and pure decay for a browse query. Reporting `round(e.relevance(), 4)`
        # here meant kn_memories and kn_recall answered the same question about
        # the same store with two different quantities - on a fresh store this
        # tool reported a flat 1.0 for every row while recall reported 0.18.
        # NOTE: `min_relevance` above still gates on DECAY alone (see
        # blend_match_and_recency); the reported number and the filter
        # threshold are deliberately different axes.
        now = datetime.now(UTC)
        items = [
            {
                "id": e.id,
                "type": e.type,
                # namespace on every experience shape too (uniform invariant
                # for downstream namespace-based access filters).
                "namespace": e.namespace,
                "content": e.content,
                "confidence": e.confidence,
                "relevance": _reported_relevance(e, now),
                "relevance_kind": e.reported_relevance_kind(),
                "tags": e.tags,
            }
            for e in experiences
        ]
        return _json({"_v": "1.0", "count": len(items), "experiences": items})

    @mcp.tool()
    async def kn_prune(
        threshold: Annotated[
            float,
            Field(
                description=(
                    "DELETES experiences whose RECENCY (time-decay age) is "
                    "below this. NOT match quality - raising it deletes older "
                    "rows regardless of how good they are."
                ),
                ge=0.0,
                le=1.0,
            ),
        ] = 0.01,
    ) -> str:
        """Remove expired experiences (archive first)."""
        s = await _init()
        pruned = await s["experience"].prune(threshold=threshold)
        return _json(
            {
                "_v": "1.0",
                "pruned_count": len(pruned),
                "pruned_ids": pruned,
            }
        )

    @mcp.tool()
    async def kn_promote_pending(
        limit: Annotated[
            int,
            Field(
                description=(
                    "Maximum experiences to promote in this call. "
                    "Bounds a single sweep so it cannot block on a "
                    "large promotion backlog."
                ),
                ge=1,
                le=10000,
            ),
        ] = 100,
    ) -> str:
        """Promote experiences flagged by the auto-promote SQL trigger.

        The exp_auto_promote trigger sets needs_promotion=1 when an
        experience's access_count crosses 5 (via the read-path
        touch_accessed wiring from Phase 8). This tool consumes those
        flags and turns each flagged experience into a permanent graph
        node via the existing _promote() path.

        Idempotent: repeatedly safe to call; no-op when nothing is
        flagged. Returns stats including the list of newly created
        node ids.
        """
        s = await _init()
        stats = await s["experience"].promote_pending(limit=limit)
        return _json({"_v": "1.0", **stats})

    # ── Idea tools (2) ───────────────────────────────────────

    @mcp.tool()
    async def kn_idea(
        title: Annotated[str, Field(description="Idea title")],
        idea_id: Annotated[
            str | None,
            Field(description="Idea ID (omit to create new)"),
        ] = None,
        category: Annotated[
            str | None,
            Field(description="Category classification"),
        ] = None,
        score: Annotated[
            float | None,
            Field(description="Numerical score"),
        ] = None,
        status: Annotated[
            str | None,
            Field(description="Status: draft|evaluating|approved|implementing|done|archived"),
        ] = None,
        link_to: Annotated[
            str | None,
            Field(description="Node ID to link this idea to"),
        ] = None,
    ) -> str:
        """Create or update idea with graph links."""
        if not title or not title.strip():
            return _json({"_v": "1.0", "error": "title is required"})

        s = await _init()
        ideas_engine = s["ideas"]

        if idea_id:
            # Update existing
            updates: dict[str, Any] = {"title": title.strip()}
            if category is not None:
                updates["category"] = category
            if score is not None:
                updates["score"] = score
            if status is not None:
                updates["status"] = status
            try:
                idea = await ideas_engine.update(idea_id, **updates)
            except ValueError as e:
                return _json({"_v": "1.0", "error": str(e)})
            if not idea:
                return _json({"_v": "1.0", "error": f"Idea not found: {idea_id}"})
        else:
            # Create new
            try:
                idea = await ideas_engine.create(
                    title=title.strip(),
                    category=category,
                    score=score,
                )
            except ValueError as e:
                return _json({"_v": "1.0", "error": str(e)})

        result: dict[str, Any] = {
            "_v": "1.0",
            "id": idea.id,
            "title": idea.title,
            "status": idea.status,
            "category": idea.category,
            "score": idea.score,
        }

        # Optional graph link
        if link_to:
            edge = await ideas_engine.link_to_node(idea.id, link_to)
            result["linked_to"] = link_to if edge else None
            if not edge:
                result["link_error"] = f"Node not found: {link_to}"

        return _json(result)

    @mcp.tool()
    async def kn_ideas(
        status: Annotated[
            str | None,
            Field(description="Filter by status"),
        ] = None,
        category: Annotated[
            str | None,
            Field(description="Filter by category"),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max results", ge=1, le=50),
        ] = 10,
        offset: Annotated[
            int,
            Field(description="Pagination offset", ge=0),
        ] = 0,
    ) -> str:
        """List and filter ideas by status/score."""
        s = await _init()
        ideas_list = await s["ideas"].list_ideas(
            status=status,
            category=category,
            limit=limit,
            offset=offset,
        )
        items = [
            {
                "id": i.id,
                "title": i.title,
                "status": i.status,
                "category": i.category,
                "score": i.score,
            }
            for i in ideas_list
        ]
        return _json({"_v": "1.0", "count": len(items), "ideas": items})

    # ── Intelligence tools (5) ────────────────────────────────

    @mcp.tool()
    async def kn_learn(
        content: Annotated[str, Field(description="What was learned/decided/discovered")],
        type: Annotated[
            str,
            Field(description="decision|pattern|solution|workaround|gotcha|preference"),
        ],
        context: Annotated[
            str | None,
            Field(description="Situation when this was learned"),
        ] = None,
        confidence: Annotated[
            str,
            Field(description="high=permanent, medium=likely, low=exploratory"),
        ] = "high",
        tags: Annotated[
            list[str] | None,
            Field(description="Tags for categorization"),
        ] = None,
        namespace: Annotated[
            str,
            Field(
                description="Namespace for multi-tenant isolation "
                "(default 'knowledge')",
            ),
        ] = "knowledge",
        with_candidates: Annotated[
            bool,
            Field(
                description="Return up to 5 FTS5-matched related nodes "
                "in candidates[] so the caller can decide whether to "
                "invoke kn_judge for a relationship verb. Set False "
                "for bulk-save scripts that do not need the hook.",
            ),
        ] = True,
    ) -> str:
        """Store knowledge from conversation. Creates node (high) or experience (medium/low)."""
        if not content or not content.strip():
            return _json({"_v": "1.0", "error": "content is required"})

        s = await _init()
        try:
            result = await s["intel"].learn(
                content=content.strip(),
                type=type,
                context=context,
                confidence=confidence,
                tags=tags,
                namespace=namespace,
                with_candidates=with_candidates,
            )
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

        return _json(result)

    @mcp.tool()
    async def kn_recall(
        topic: Annotated[
            str | None,
            Field(description="Topic to recall knowledge about"),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max results", ge=1, le=50),
        ] = 10,
        min_relevance: Annotated[
            float,
            Field(
                description=(
                    "Minimum score 0.0-1.0. THE SCALE DIFFERS BY ROW TYPE: "
                    "it gates node rows on match strength (bm25, or embedding "
                    "cosine when semantic recall is on) and experience rows on "
                    "recency (time-decay). One number, two meanings - read "
                    "each row's `relevance_kind` to see which it got."
                ),
                ge=0.0,
                le=1.0,
            ),
        ] = 0.0,
    ) -> str:
        """Surface relevant past knowledge for context."""
        s = await _init()
        results = await s["intel"].recall(
            topic=topic,
            limit=limit,
            min_relevance=min_relevance,
        )
        return _json(
            {
                "_v": "1.0",
                "count": len(results),
                "results": results,
            }
        )

    @mcp.tool()
    async def kn_crossref(
        problem: Annotated[str, Field(description="Problem description to find solutions for")],
        limit: Annotated[
            int,
            Field(description="Max results", ge=1, le=50),
        ] = 10,
    ) -> str:
        """Find similar solutions from other workspaces."""
        if not problem or not problem.strip():
            return _json({"_v": "1.0", "error": "problem is required"})

        s = await _init()
        try:
            results = await s["intel"].crossref(
                problem=problem.strip(),
                limit=limit,
            )
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

        return _json(
            {
                "_v": "1.0",
                "count": len(results),
                "results": results,
            }
        )

    @mcp.tool()
    async def kn_context(
        keywords: Annotated[str, Field(description="Keywords to find relevant context for")],
        detail: Annotated[
            str,
            Field(description="summary or full"),
        ] = "summary",
        limit: Annotated[
            int,
            Field(description="Max results", ge=1, le=50),
        ] = 10,
    ) -> str:
        """Keywords to relevant subgraph with progressive disclosure."""
        s = await _init()
        result = await s["intel"].context(
            keywords=keywords,
            detail=detail,
            limit=limit,
        )
        return _json(result)

    @mcp.tool()
    async def kn_related(
        node_id: Annotated[str, Field(description="Starting node ID")],
        depth: Annotated[
            int,
            Field(description="Traversal depth", ge=1, le=5),
        ] = 1,
        edge_type: Annotated[
            str | None,
            Field(description="Filter by edge type"),
        ] = None,
    ) -> str:
        """Find nodes connected to a starting point."""
        if not node_id or not node_id.strip():
            return _json({"_v": "1.0", "error": "node_id is required"})

        s = await _init()
        results = await s["intel"].related(
            node_id=node_id.strip(),
            depth=depth,
            edge_type=edge_type,
        )
        return _json(
            {
                "_v": "1.0",
                "count": len(results),
                "results": results,
            }
        )

    @mcp.tool()
    async def kn_doctor(
        check: Annotated[
            str | None,
            Field(
                description="Run a single check by ID; omit to run all. "
                "Known: check_lock_mode, check_fts_index_health, "
                "check_promoted_experience_consistency, "
                "check_namespace_distribution, check_orphan_edges",
            ),
        ] = None,
    ) -> str:
        """Read-only Kairn health diagnostics.

        Returns a structured envelope with per-check verdicts and a
        roll-up summary. Identical JSON shape to `kairn doctor --json`
        (envelope parity). Safe to call any time; checks never mutate
        workspace state.
        """
        s = await _init()
        try:
            report = await run_checks(s["store"], only=check)
            return _json(report)
        except ValueError as e:
            return _json({"_v": "1.0", "error": str(e)})

    # ── Resources (3) ──────────────────────────────────────────

    @mcp.resource("kn://status")
    async def kn_resource_status() -> str:
        """Graph and system overview."""
        s = await _init()
        stats = await s["graph"].stats()
        projects = await s["memory"].list_projects(active_only=True)
        active = projects[0] if projects else None
        return _json(
            {
                "_v": "1.0",
                "graph": stats,
                "active_project": {
                    "id": active.id,
                    "name": active.name,
                    "phase": active.phase,
                }
                if active
                else None,
            }
        )

    @mcp.resource("kn://projects")
    async def kn_resource_projects() -> str:
        """All projects with progress summaries."""
        s = await _init()
        mem = s["memory"]
        projects = await mem.list_projects()
        items = []
        for p in projects:
            progress = await mem.get_progress(p.id, limit=3)
            items.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "phase": p.phase,
                    "active": p.active,
                    "goals": p.goals,
                    "recent_progress": [{"action": e.action, "type": e.type} for e in progress],
                }
            )
        return _json({"_v": "1.0", "count": len(items), "projects": items})

    @mcp.resource("kn://memories")
    async def kn_resource_memories() -> str:
        """Recent high-relevance experiences."""
        s = await _init()
        experiences = await s["experience"].search(
            min_relevance=0.1,
            limit=20,
        )
        # Same helper as kn_memories / kn_recall. This is a browse read, so it
        # resolves to pure decay today; going through the shared helper is what
        # keeps it correct if a text filter is ever added here.
        now = datetime.now(UTC)
        items = [
            {
                "id": e.id,
                "type": e.type,
                "content": e.content[:200],
                "confidence": e.confidence,
                "relevance": _reported_relevance(e, now),
                "relevance_kind": e.reported_relevance_kind(),
            }
            for e in experiences
        ]
        return _json({"_v": "1.0", "count": len(items), "experiences": items})

    # ── Prompts (2) ──────────────────────────────────────────

    @mcp.prompt()
    async def kn_bootup() -> str:
        """Session start — load active project, recent progress, and top memories."""
        s = await _init()
        mem = s["memory"]

        # Active project
        projects = await mem.list_projects(active_only=True)
        active = projects[0] if projects else None

        # Recent progress
        progress_lines = []
        if active:
            entries = await mem.get_progress(active.id, limit=5)
            for e in entries:
                prefix = "FAIL" if e.type == "failure" else "OK"
                progress_lines.append(f"  [{prefix}] {e.action}")

        # Top experiences
        experiences = await s["experience"].search(min_relevance=0.3, limit=5)
        memory_lines = [f"  [{e.type}] {e.content[:80]}" for e in experiences]

        # Build context
        parts = ["# Kairn Session Context\n"]

        if active:
            parts.append(f"## Active Project: {active.name}")
            parts.append(f"Phase: {active.phase}")
            if active.goals:
                parts.append("Goals: " + ", ".join(active.goals))
            if progress_lines:
                parts.append("\nRecent progress:")
                parts.extend(progress_lines)
        else:
            parts.append("No active project. Use kn_project to create one.")

        if memory_lines:
            parts.append("\n## Key Memories")
            parts.extend(memory_lines)

        # Ideas in progress
        ideas = await s["ideas"].list_ideas(status="implementing", limit=3)
        if ideas:
            parts.append("\n## Ideas in Progress")
            for idea in ideas:
                parts.append(f"  - {idea.title} ({idea.status})")

        return "\n".join(parts)

    @mcp.prompt()
    async def kn_review() -> str:
        """Session review — summarize what happened and suggest next steps."""
        s = await _init()
        mem = s["memory"]

        projects = await mem.list_projects(active_only=True)
        active = projects[0] if projects else None

        parts = ["# Session Review\n"]

        if active:
            parts.append(f"## Project: {active.name} ({active.phase})")

            # All progress this session (recent entries)
            progress = await mem.get_progress(active.id, limit=10)
            successes = [e for e in progress if e.type == "progress"]
            failures = [e for e in progress if e.type == "failure"]

            if successes:
                parts.append(f"\n### Completed ({len(successes)})")
                for e in successes:
                    parts.append(f"  - {e.action}")
                    if e.result:
                        parts.append(f"    Result: {e.result}")

            if failures:
                parts.append(f"\n### Issues ({len(failures)})")
                for e in failures:
                    parts.append(f"  - {e.action}")
                    if e.result:
                        parts.append(f"    Error: {e.result}")
                    if e.next_step:
                        parts.append(f"    Next: {e.next_step}")

            # Suggest next step from most recent entry
            if progress and progress[0].next_step:
                parts.append("\n## Suggested Next Step")
                parts.append(f"{progress[0].next_step}")
        else:
            parts.append("No active project to review.")

        # Experience stats
        all_exp = await s["experience"].search(limit=50)
        if all_exp:
            by_type: dict[str, int] = {}
            for e in all_exp:
                by_type[e.type] = by_type.get(e.type, 0) + 1
            parts.append("\n## Memory Stats")
            for t, count in sorted(by_type.items()):
                parts.append(f"  {t}: {count}")

        return "\n".join(parts)

    return mcp
