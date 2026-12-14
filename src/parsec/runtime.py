"""Shared runtime builder for OrchestratorLoop and its dependencies (G7).

Replaces the five duplicated copies of store/gateway/fetcher/provider/registry
assembly in `cli`, `replay`, `fork`, `refresh` and `evals.runner`.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass

import httpx

from parsec.config import CacheMode, Clock, RunConfig
from parsec.gateway.base import ModelAdapter
from parsec.gateway.gateway import ModelGateway
from parsec.loop.agent import OrchestratorLoop
from parsec.retrieval.fetcher import USER_AGENT, Fetcher
from parsec.retrieval.providers import build_search_provider
from parsec.retrieval.robots import RobotsPolicy
from parsec.retrieval.search_provider import SearchProvider
from parsec.store.blobs import BlobStore
from parsec.store.coverage import CoverageLedger
from parsec.store.dag import DagStore
from parsec.store.documents import DocumentStore
from parsec.store.event_log import EventLog
from parsec.store.ledger import Ledger
from parsec.store.notebook import Notebook
from parsec.store.sessions import SessionStore
from parsec.store.spans import SpanStore
from parsec.tools.base import ToolContext, ToolRegistry
from parsec.tools.subagent import subagent_tools


class _Unset:
    pass


_UNSET = _Unset()


@dataclass(frozen=True)
class Runtime:
    """Wired session dependencies around one OrchestratorLoop."""

    event_log: EventLog
    ledger: Ledger
    sessions: SessionStore
    documents: DocumentStore
    spans: SpanStore
    dag: DagStore
    coverage: CoverageLedger
    notebook: Notebook
    gateway: ModelGateway
    fetcher: Fetcher
    provider: SearchProvider | None
    registry: ToolRegistry
    ctx: ToolContext
    loop: OrchestratorLoop


def build_adapter(config: RunConfig) -> ModelAdapter:
    """Build a live model adapter from `config` (anthropic or bedrock)."""
    if config.adapter == "anthropic":
        from parsec.gateway.anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(
            max_retries=config.model_max_retries, timeout=config.request_timeout_s
        )
    if config.adapter == "bedrock":
        from parsec.gateway.bedrock_adapter import BedrockAdapter

        return BedrockAdapter(
            aws_region=config.aws_region or os.environ.get("AWS_REGION"),
            aws_profile=config.aws_profile,
            max_retries=config.model_max_retries,
            timeout=config.request_timeout_s,
        )
    raise SystemExit(
        f"adapter {config.adapter!r} is not runnable from `parsec ask` without a test adapter factory"
    )


def build_runtime(
    config: RunConfig,
    conn: sqlite3.Connection,
    blobs: BlobStore,
    clock: Clock,
    adapter: ModelAdapter,
    *,
    cache_mode: CacheMode | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    respect_robots: bool | None = None,
    search_provider: SearchProvider | _Unset | None = _UNSET,
    parent_session_id: str | None = None,
    event_log: EventLog | None = None,
    sessions: SessionStore | None = None,
) -> Runtime:
    """Assemble stores, gateway, fetcher, search provider, tool registry and
    OrchestratorLoop from one config."""
    ev_log = event_log if event_log is not None else EventLog(conn, clock)
    sess_store = sessions if sessions is not None else SessionStore(conn, clock)
    ledger = Ledger(conn, clock)
    documents = DocumentStore(conn, clock)
    spans = SpanStore(conn)
    dag = DagStore(conn, ev_log)
    coverage = CoverageLedger(conn, ev_log)
    notebook = Notebook(conn, ev_log, clock)

    gateway = ModelGateway(adapter, ev_log, blobs, ledger, config)

    effective_mode = cache_mode if cache_mode is not None else config.cache_mode
    use_robots = config.respect_robots if respect_robots is None else respect_robots
    user_agent = USER_AGENT + (f" contact:{config.contact}" if config.contact else "")
    robots = (
        RobotsPolicy(conn, clock, user_agent, config.robots_ttl_s, transport=transport)
        if use_robots
        else None
    )
    fetcher = Fetcher(
        documents,
        blobs,
        clock,
        effective_mode,
        transport=transport,
        robots=robots,
        user_agent=user_agent,
    )
    provider: SearchProvider | None = (
        build_search_provider(config, conn, clock, transport=transport)
        if isinstance(search_provider, _Unset)
        else search_provider
    )
    registry = ToolRegistry(
        subagent_tools(config, provider, fetcher, spans, dag, documents)
    )
    ctx = ToolContext(conn, blobs, ev_log, ledger, config, clock)
    loop = OrchestratorLoop(
        config,
        gateway,
        registry,
        ctx,
        sess_store,
        dag,
        spans,
        documents,
        coverage,
        notebook,
        parent_session_id=parent_session_id,
    )
    return Runtime(
        event_log=ev_log,
        ledger=ledger,
        sessions=sess_store,
        documents=documents,
        spans=spans,
        dag=dag,
        coverage=coverage,
        notebook=notebook,
        gateway=gateway,
        fetcher=fetcher,
        provider=provider,
        registry=registry,
        ctx=ctx,
        loop=loop,
    )
