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
from parsec.models.tools import SearchBroadInput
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


def _walk_blob_refs(value: Any, required: set[str], *, key: str | None = None) -> None:
    """Collect blob SHAs from a decoded JSON payload.

    Only values stored under a declared blob-reference field (a key ending in
    `_blob`: `request_blob`, `response_blob`, `full_blob`, `answer_blob`, ...)
    count. A free-text field such as the SESSION_STARTED query that happens
    to look like a SHA must never pull an unrelated blob into the export."""
    if isinstance(value, str):
        if key is not None and key.endswith("_blob") and _SHA_RE.fullmatch(value):
            required.add(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _walk_blob_refs(v, required, key=k if isinstance(k, str) else None)
    elif isinstance(value, list):
        for item in value:
            _walk_blob_refs(item, required, key=key)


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

    required_blobs: set[str] = set()
    referenced_doc_hashes: set[str] = set()
    referenced_span_ids: set[str] = set()
    referenced_search_keys: set[tuple[str, str]] = set()
    domains: set[str] = set()
    fetch_records: dict[str, tuple[str, str, str]] = {}  # cache_key -> (url, doc_hash, mode)
    fetch_urls: dict[str, str] = {}  # doc_hash -> URL this scope's own fetch recorded
    # (session_id, tool_use_id) -> search_broad input, to pair with its result.
    search_intents: dict[tuple[str, str], tuple[str, str, int]] = {}
    # (provider, query_norm, k, full_blob) for every successful search_broad call.
    search_results: list[tuple[str, str, int, str]] = []
    replay_issues: list[str] = []

    session_providers: dict[str, str] = {}
    for srow in session_rows:
        sid = str(srow["session_id"])
        ans = srow["answer_blob"]
        if isinstance(ans, str) and _SHA_RE.fullmatch(ans):
            required_blobs.add(ans)
        else:
            # run_replay compares answer blobs; with none recorded it cannot
            # verify the replay whatever else the export carries.
            replay_issues.append(f"session {sid} has no recorded answer")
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
        _walk_blob_refs(payload, required_blobs)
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
                if isinstance(url, str) and url:
                    fetch_urls.setdefault(dh, url)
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
                q_norm = normalize_query(inp["query"])
                referenced_search_keys.add((provider, q_norm))
                tool_use_id = payload.get("tool_use_id")
                if isinstance(tool_use_id, str):
                    try:
                        k = SearchBroadInput.model_validate(inp).k
                    except ValueError:
                        k = None
                    if k is not None:
                        search_intents[(str(ev["session_id"]), tool_use_id)] = (
                            provider,
                            q_norm,
                            k,
                        )
        elif etype == EventType.TOOL_RESULT.value and payload.get("ok"):
            intent = search_intents.get((str(ev["session_id"]), str(payload.get("tool_use_id"))))
            full_blob = payload.get("full_blob")
            if intent is not None and isinstance(full_blob, str):
                search_results.append((*intent, full_blob))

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
        _walk_blob_refs(payload, required_blobs)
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
        _walk_blob_refs(payload, required_blobs)

    if referenced_span_ids:
        span_list = sorted(referenced_span_ids)
        for row in conn.execute(
            f"SELECT DISTINCT doc_hash FROM spans WHERE span_id IN ({_placeholders(len(span_list))})",
            span_list,
        ):
            referenced_doc_hashes.add(str(row["doc_hash"]))

    # Resolve documents.
    doc_hashes_set: set[str] = set()
    doc_fetched_ts: dict[str, str] = {}
    if referenced_doc_hashes:
        dh_list = sorted(referenced_doc_hashes)
        for drow in conn.execute(
            f"SELECT doc_hash, url, fetched_ts, raw_blob, text_blob "
            f"FROM documents WHERE doc_hash IN ({_placeholders(len(dh_list))})",
            dh_list,
        ):
            dh = str(drow["doc_hash"])
            doc_hashes_set.add(dh)
            doc_fetched_ts[dh] = str(drow["fetched_ts"])
            host = _host_of(str(drow["url"]))
            if host:
                domains.add(host)
            for col in ("raw_blob", "text_blob"):
                sha = drow[col]
                if isinstance(sha, str) and _SHA_RE.fullmatch(sha):
                    required_blobs.add(sha)

    missing_doc_hashes = frozenset(referenced_doc_hashes - doc_hashes_set)
    if missing_doc_hashes:
        replay_issues.append(f"{len(missing_doc_hashes)} referenced document(s) missing")

    # Resolve cache_index rows by the cache keys this scope's own fetches
    # recorded (never by doc_hash: identical bytes fetched by another session
    # from another URL share the hash but not the key). A live row is reused
    # only when it still maps the key to the document this scope recorded;
    # otherwise — overwritten by a later re-fetch, or gone — one row is
    # synthesized from the recorded fetch.
    cache_keys_set: set[str] = set()
    synthesized: list[dict[str, Any]] = []
    for ck, (url, dh, mode) in fetch_records.items():
        if dh not in doc_hashes_set:
            continue
        crow = conn.execute(
            "SELECT doc_hash FROM cache_index WHERE cache_key=?", (ck,)
        ).fetchone()
        if crow is not None and str(crow["doc_hash"]) == dh:
            cache_keys_set.add(ck)
            continue
        synthesized.append(
            {
                "cache_key": ck,
                "url": url,
                "doc_hash": dh,
                "fetched_ts": doc_fetched_ts[dh],
                "mode": mode,
            }
        )

    # Resolve search_cache rows. A row's presence does not prove replay: a
    # later search for the same query replaces its hits. Each recorded
    # search_broad result (its full_blob) must match what the row now serves.
    present_search_keys: set[tuple[str, str]] = set()
    cached_hits: dict[tuple[str, str], list[Any]] = {}
    for provider, q_norm in sorted(referenced_search_keys):
        row = conn.execute(
            "SELECT response_json FROM search_cache WHERE provider=? AND query_norm=?",
            (provider, q_norm),
        ).fetchone()
        if row is not None:
            present_search_keys.add((provider, q_norm))
            try:
                hits = json.loads(row["response_json"])
            except ValueError:
                hits = None
            cached_hits[(provider, q_norm)] = hits if isinstance(hits, list) else []
        elif provider != "fixture":
            replay_issues.append(f"search_cache missing {provider}:{q_norm}")
    unverified_search: set[tuple[str, str]] = set()
    for provider, q_norm, k, full_blob in search_results:
        # The fixture provider is never served from search_cache on replay.
        if provider == "fixture" or (provider, q_norm) not in cached_hits:
            continue
        try:
            recorded = json.loads(blobs.get_text(full_blob)).get("hits")
        except (OSError, ValueError, AttributeError):
            recorded = None
        if recorded != cached_hits[(provider, q_norm)][:k]:
            unverified_search.add((provider, q_norm))
    for provider, q_norm in sorted(unverified_search):
        replay_issues.append(
            f"search_cache {provider}:{q_norm} no longer holds the hits this session saw"
        )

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
    present_blobs = frozenset(sha for sha in required_blobs if blobs.exists(sha))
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
