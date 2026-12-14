"""Session reference closure for scoped corpus exports (E8).

A Parsec data directory mixes session-keyed tables (`sessions`, `events`,
`nodes`, `edges`, `coverage`, `notebook`, `ledger`) with shared tables
(`documents`, `cache_index`, `spans`, `search_cache`, `robots_cache`) and a
content-addressed blob store. Nothing in SQLite foreign-keys a session to the
documents, caches or blobs it touched — those links live inside JSON payloads.

`session_closure` walks from a requested set of session IDs to every row and
blob those sessions reference, so a case export carries only its own session
and never leaks unrelated runs from the same data directory.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from parsec.models.events import EventType
from parsec.retrieval.search_provider import normalize_query
from parsec.store.blobs import BlobStore

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

SESSION_KEYED_TABLES: tuple[str, ...] = (
    "sessions",
    "events",
    "nodes",
    "edges",
    "coverage",
    "notebook",
    "ledger",
)


@dataclass(frozen=True)
class Closure:
    """Every row key and blob SHA reachable from one or more sessions."""

    sessions: tuple[str, ...]
    parents: tuple[str, ...]
    excluded_parents: tuple[str, ...]
    doc_hashes: frozenset[str]
    missing_doc_hashes: frozenset[str]
    cache_keys: frozenset[str]
    synthesized_cache_rows: tuple[dict[str, Any], ...]
    blobs: frozenset[str]
    missing_blobs: frozenset[str]
    search_keys: frozenset[tuple[str, str]]
    robots_domains: frozenset[str]
    hosts: tuple[str, ...]
    table_counts: dict[str, int]
    replay_issues: tuple[str, ...]

    @property
    def replayable(self) -> bool:
        return not self.replay_issues


def _placeholders(n: int) -> str:
    return ",".join("?" for _ in range(n))


def _walk_json_shas(
    value: Any,
    candidates: set[str],
    required: set[str],
    *,
    key: str | None = None,
) -> None:
    """Collect every 64-hex string in a decoded JSON payload; values stored
    under `*_blob` keys are also recorded as required blobs."""
    if isinstance(value, str):
        if _SHA_RE.fullmatch(value):
            candidates.add(value)
            if key is not None and key.endswith("_blob"):
                required.add(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _walk_json_shas(v, candidates, required, key=k if isinstance(k, str) else None)
    elif isinstance(value, list):
        for item in value:
            _walk_json_shas(item, candidates, required)


def _host_of(url: str | None) -> str | None:
    if not url:
        return None
    netloc = urlsplit(url).netloc.lower()
    return netloc or None


def _session_parents(row: sqlite3.Row) -> list[str]:
    found: list[str] = []
    parent_id = row["parent_session_id"]
    if isinstance(parent_id, str) and parent_id:
        found.append(parent_id)
    try:
        cfg = json.loads(row["config_json"])
    except ValueError:
        cfg = {}
    if isinstance(cfg, dict):
        refresh_of = cfg.get("refresh_of")
        if isinstance(refresh_of, str) and refresh_of and refresh_of not in found:
            found.append(refresh_of)
    return found


def session_closure(
    conn: sqlite3.Connection,
    blobs: BlobStore,
    session_ids: Sequence[str],
    *,
    include_parents: bool = False,
) -> Closure:
    """Walk all database rows and blobs referenced by `session_ids`.

    Parent sessions referenced by `sessions.parent_session_id` or
    `config_json.refresh_of` are always discovered and listed in
    `Closure.parents`, but included in `Closure.sessions` only when
    `include_parents=True`.
    """
    requested = list(dict.fromkeys(session_ids))
    if not requested:
        raise ValueError("at least one session_id is required")

    for sid in requested:
        exists = conn.execute(
            "SELECT 1 FROM sessions WHERE session_id=?", (sid,)
        ).fetchone()
        if exists is None:
            raise KeyError(f"unknown session: {sid}")

    # Discover ancestor sessions transitively (guarded against cycles).
    requested_set = set(requested)
    discovered_parents: list[str] = []
    existing_parents: set[str] = set()
    visited: set[str] = set(requested)
    queue: list[str] = list(requested)
    while queue:
        sid = queue.pop(0)
        row = conn.execute(
            "SELECT parent_session_id, config_json FROM sessions WHERE session_id=?", (sid,)
        ).fetchone()
        if row is None:
            continue
        for parent_id in _session_parents(row):
            if parent_id in visited:
                continue
            visited.add(parent_id)
            if parent_id not in requested_set:
                discovered_parents.append(parent_id)
            p_row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (parent_id,)
            ).fetchone()
            if p_row is not None:
                existing_parents.add(parent_id)
                queue.append(parent_id)

    included_set = set(requested)
    if include_parents:
        included_set |= existing_parents

    # Order included sessions by table insertion order (rowid) so exports match
    # the database's own order.
    in_clause = _placeholders(len(included_set))
    session_rows = conn.execute(
        f"SELECT session_id, config_json, answer_blob, parent_session_id "
        f"FROM sessions WHERE session_id IN ({in_clause}) ORDER BY rowid",
        tuple(included_set),
    ).fetchall()
    included_sessions = tuple(str(r["session_id"]) for r in session_rows)
    excluded_parents = tuple(p for p in discovered_parents if p not in included_set)

    candidate_blobs: set[str] = set()
    required_blobs: set[str] = set()
    referenced_doc_hashes: set[str] = set()
    referenced_span_ids: set[str] = set()
    referenced_search_keys: set[tuple[str, str]] = set()
    domains: set[str] = set()
    fetch_records: dict[str, tuple[str, str, str]] = {}  # cache_key -> (url, doc_hash, mode)
    replay_issues: list[str] = []

    session_providers: dict[str, str] = {}
    for srow in session_rows:
        sid = str(srow["session_id"])
        ans = srow["answer_blob"]
        if isinstance(ans, str) and _SHA_RE.fullmatch(ans):
            candidate_blobs.add(ans)
            required_blobs.add(ans)
        try:
            cfg = json.loads(srow["config_json"])
        except ValueError:
            cfg = {}
        provider = cfg.get("search_provider", "fixture") if isinstance(cfg, dict) else "fixture"
        session_providers[sid] = str(provider)
        refresh_of = cfg.get("refresh_of") if isinstance(cfg, dict) else None
        if isinstance(refresh_of, str) and refresh_of and refresh_of not in included_set:
            if refresh_of in existing_parents:
                replay_issues.append(
                    f"refresh parent {refresh_of} is excluded (pass --include-parents)"
                )
            else:
                replay_issues.append(f"refresh parent {refresh_of} is missing from database")

    # Walk events in insertion order.
    for ev in conn.execute(
        f"SELECT session_id, event_type, payload_json FROM events "
        f"WHERE session_id IN ({in_clause}) ORDER BY rowid",
        included_sessions,
    ):
        try:
            payload = json.loads(ev["payload_json"])
        except ValueError:
            continue
        _walk_json_shas(payload, candidate_blobs, required_blobs)
        if not isinstance(payload, dict):
            continue
        etype = ev["event_type"]
        if etype == EventType.FETCH_PERFORMED.value:
            dh = payload.get("doc_hash")
            url = payload.get("url")
            ck = payload.get("cache_key")
            mode = payload.get("mode")
            if isinstance(dh, str) and dh:
                referenced_doc_hashes.add(dh)
                if isinstance(ck, str) and ck and isinstance(url, str) and url:
                    fetch_records[ck] = (
                        url,
                        dh,
                        str(mode) if isinstance(mode, str) and mode else "record",
                    )
            host = _host_of(url if isinstance(url, str) else None)
            if host:
                domains.add(host)
        elif etype == EventType.SPAN_INDEXED.value:
            dh = payload.get("doc_hash")
            if isinstance(dh, str) and dh:
                referenced_doc_hashes.add(dh)
        elif etype == EventType.TOOL_INTENT.value and payload.get("tool_name") == "search_broad":
            inp = payload.get("input")
            if isinstance(inp, dict) and isinstance(inp.get("query"), str):
                provider = session_providers.get(str(ev["session_id"]), "fixture")
                referenced_search_keys.add((provider, normalize_query(inp["query"])))

    # Walk nodes and edges.
    for node in conn.execute(
        f"SELECT node_type, payload_json FROM nodes "
        f"WHERE session_id IN ({in_clause}) ORDER BY rowid",
        included_sessions,
    ):
        try:
            payload = json.loads(node["payload_json"])
        except ValueError:
            continue
        _walk_json_shas(payload, candidate_blobs, required_blobs)
        if not isinstance(payload, dict):
            continue
        if node["node_type"] == "SourceSpan":
            dh = payload.get("doc_hash")
            if isinstance(dh, str) and dh:
                referenced_doc_hashes.add(dh)
            sid_ref = payload.get("span_id")
            if isinstance(sid_ref, str) and sid_ref:
                referenced_span_ids.add(sid_ref)
            host = _host_of(payload.get("url") if isinstance(payload.get("url"), str) else None)
            if host:
                domains.add(host)
        elif node["node_type"] == "Premise":
            refs = payload.get("span_refs")
            if isinstance(refs, list):
                for ref in refs:
                    if isinstance(ref, str) and ref:
                        referenced_span_ids.add(ref)

    for edge in conn.execute(
        f"SELECT payload_json FROM edges WHERE session_id IN ({in_clause}) ORDER BY rowid",
        included_sessions,
    ):
        try:
            payload = json.loads(edge["payload_json"])
        except ValueError:
            continue
        _walk_json_shas(payload, candidate_blobs, required_blobs)

    if referenced_span_ids:
        span_list = sorted(referenced_span_ids)
        for row in conn.execute(
            f"SELECT DISTINCT doc_hash FROM spans WHERE span_id IN ({_placeholders(len(span_list))})",
            span_list,
        ):
            referenced_doc_hashes.add(str(row["doc_hash"]))

    # Resolve documents.
    doc_hashes_set: set[str] = set()
    doc_meta: dict[str, tuple[str, str]] = {}  # doc_hash -> (url, fetched_ts)
    if referenced_doc_hashes:
        dh_list = sorted(referenced_doc_hashes)
        for drow in conn.execute(
            f"SELECT doc_hash, url, fetched_ts, raw_blob, text_blob "
            f"FROM documents WHERE doc_hash IN ({_placeholders(len(dh_list))})",
            dh_list,
        ):
            dh = str(drow["doc_hash"])
            doc_hashes_set.add(dh)
            doc_meta[dh] = (str(drow["url"]), str(drow["fetched_ts"]))
            host = _host_of(str(drow["url"]))
            if host:
                domains.add(host)
            for col in ("raw_blob", "text_blob"):
                sha = drow[col]
                if isinstance(sha, str) and _SHA_RE.fullmatch(sha):
                    candidate_blobs.add(sha)
                    required_blobs.add(sha)

    missing_doc_hashes = frozenset(referenced_doc_hashes - doc_hashes_set)
    if missing_doc_hashes:
        replay_issues.append(f"{len(missing_doc_hashes)} referenced document(s) missing")

    # Resolve cache_index rows pointing to included documents, plus fallback
    # rows for URLs this session fetched whose shared cache_index entry was
    # later overwritten by another session.
    cache_keys_set: set[str] = set()
    if doc_hashes_set:
        dh_list = sorted(doc_hashes_set)
        for crow in conn.execute(
            f"SELECT cache_key FROM cache_index WHERE doc_hash IN ({_placeholders(len(dh_list))})",
            dh_list,
        ):
            cache_keys_set.add(str(crow["cache_key"]))

    synthesized: list[dict[str, Any]] = []
    for ck, (url, dh, mode) in fetch_records.items():
        if ck in cache_keys_set or dh not in doc_hashes_set:
            continue
        doc_url, fetched_ts = doc_meta[dh]
        synthesized.append(
            {
                "cache_key": ck,
                "url": doc_url or url,
                "doc_hash": dh,
                "fetched_ts": fetched_ts,
                "mode": mode,
            }
        )

    # Resolve search_cache rows.
    present_search_keys: set[tuple[str, str]] = set()
    for provider, q_norm in sorted(referenced_search_keys):
        row = conn.execute(
            "SELECT 1 FROM search_cache WHERE provider=? AND query_norm=?",
            (provider, q_norm),
        ).fetchone()
        if row is not None:
            present_search_keys.add((provider, q_norm))
        elif provider != "fixture":
            replay_issues.append(f"search_cache missing {provider}:{q_norm}")

    # Resolve robots_cache rows.
    present_robots_domains: set[str] = set()
    if domains:
        dom_list = sorted(domains)
        for rrow in conn.execute(
            f"SELECT domain FROM robots_cache WHERE domain IN ({_placeholders(len(dom_list))})",
            dom_list,
        ):
            present_robots_domains.add(str(rrow["domain"]))

    # Resolve blobs.
    present_blobs = frozenset(
        sha for sha in (candidate_blobs | required_blobs) if blobs.exists(sha)
    )
    missing_blobs = frozenset(sha for sha in required_blobs if not blobs.exists(sha))
    if missing_blobs:
        replay_issues.append(f"{len(missing_blobs)} referenced blob(s) missing")

    # Compute exact row counts per portable table.
    table_counts: dict[str, int] = {}
    for table in SESSION_KEYED_TABLES:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE session_id IN ({in_clause})",
            included_sessions,
        ).fetchone()[0]
        table_counts[table] = int(count)
    table_counts["documents"] = len(doc_hashes_set)
    table_counts["cache_index"] = len(cache_keys_set) + len(synthesized)
    if doc_hashes_set:
        dh_list = sorted(doc_hashes_set)
        spans_count = conn.execute(
            f"SELECT COUNT(*) FROM spans WHERE doc_hash IN ({_placeholders(len(dh_list))})",
            dh_list,
        ).fetchone()[0]
        table_counts["spans"] = int(spans_count)
    else:
        table_counts["spans"] = 0
    table_counts["search_cache"] = len(present_search_keys)
    table_counts["robots_cache"] = len(present_robots_domains)

    return Closure(
        sessions=included_sessions,
        parents=tuple(discovered_parents),
        excluded_parents=excluded_parents,
        doc_hashes=frozenset(doc_hashes_set),
        missing_doc_hashes=missing_doc_hashes,
        cache_keys=frozenset(cache_keys_set),
        synthesized_cache_rows=tuple(synthesized),
        blobs=present_blobs,
        missing_blobs=missing_blobs,
        search_keys=frozenset(present_search_keys),
        robots_domains=frozenset(present_robots_domains),
        hosts=tuple(sorted(domains)),
        table_counts=table_counts,
        replay_issues=tuple(replay_issues),
    )
