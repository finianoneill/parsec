"""Scoped session closure and export (E8): every exported case contains only
its own session(s) and referenced records/blobs, stages atomically, and
replays cleanly in an empty directory."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
from rich.text import Text

import parsec.cli as cli
from parsec import ids
from parsec.config import RealClock, RunConfig
from parsec.db.connection import open_db
from parsec.evals.case import copy_corpus, make_case_from_session
from parsec.models.events import EventType
from parsec.replay import run_replay
from parsec.store.blobs import BlobStore
from parsec.store.documents import DocumentStore
from parsec.store.event_log import EventLog
from parsec.store.portable import (
    PORTABLE_TABLES,
    PortableCorpusError,
    export_corpus,
    export_session_corpus,
    import_corpus,
)
from parsec.store.scope import session_closure
from parsec.store.sessions import SessionStore
from parsec.store.spans import SpanStore


def _plain(out: str) -> str:
    return " ".join(Text.from_ansi(out).plain.split())


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _add_doc(
    conn,
    blobs: BlobStore,
    clock: RealClock,
    url: str,
    text: str,
    *,
    title: str = "Doc",
) -> tuple[str, str]:
    raw = f"<html><title>{title}</title><body>{text}</body></html>".encode()
    doc_hash = ids.doc_hash(raw)
    blobs.put(raw)
    text_blob = blobs.put(text)
    docs = DocumentStore(conn, clock)
    docs.put_document(doc_hash, url, "text/html", 200, len(raw), text_blob, {"title": title})
    docs.cache_put(ids.cache_key(url), url, doc_hash, "record")
    span_id = ids.span_id(doc_hash, 0, len(text))
    SpanStore(conn).put_spans(doc_hash, [(span_id, 0, len(text), text)])
    return doc_hash, span_id


def _create_synthetic_session(
    data_dir: Path,
    session_id: str,
    query: str,
    docs: list[tuple[str, str]],
    *,
    parent_session_id: str | None = None,
    refresh_of: str | None = None,
    search_provider: str = "fixture",
    search_query: str | None = None,
    search_query_norm: str | None = None,
    robots_domain: str | None = None,
) -> list[str]:
    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    clock = RealClock()
    cfg = RunConfig(
        session_id=session_id,
        query=query,
        search_provider=search_provider,  # type: ignore[arg-type]
        refresh_of=refresh_of,
    )
    sessions = SessionStore(conn, clock)
    sessions.create(cfg, parent_session_id=parent_session_id)
    ev = EventLog(conn, clock)
    doc_hashes: list[str] = []
    for url, text in docs:
        doc_hash, _span_id = _add_doc(conn, blobs, clock, url, text)
        doc_hashes.append(doc_hash)
        ev.append(
            session_id,
            "tool:fetch",
            EventType.FETCH_PERFORMED,
            {
                "cache_key": ids.cache_key(url),
                "doc_hash": doc_hash,
                "url": url,
                "status_code": 200,
                "outcome": "ok",
                "mode": "record",
            },
        )
    if search_query is not None:
        # The cache key is given as a literal, never derived here: a derived
        # key would follow a normalize_query regression and hide it.
        assert search_query_norm is not None
        ev.append(
            session_id,
            "model",
            EventType.TOOL_INTENT,
            {
                "tool_use_id": f"tu-{session_id}",
                "tool_name": "search_broad",
                "input": {"query": search_query, "k": 5},
            },
        )
        conn.execute(
            "INSERT OR REPLACE INTO search_cache (provider, query_norm, fetched_ts, response_json)"
            " VALUES (?,?,?,?)",
            (
                search_provider,
                search_query_norm,
                clock.now_iso(),
                json.dumps([{"title": session_id, "url": docs[0][0], "snippet": query, "rank": 1}]),
            ),
        )
    if robots_domain is not None:
        conn.execute(
            "INSERT OR REPLACE INTO robots_cache (domain, fetched_ts, robots_txt) VALUES (?,?,?)",
            (robots_domain, clock.now_iso(), "User-agent: *\nAllow: /\n"),
        )
    ans_blob = blobs.put(f"Answer for {session_id}: {query}")
    sessions.finish(session_id, "done", ans_blob)
    conn.commit()
    conn.close()
    return doc_hashes


def test_shared_document_is_exported_once_and_only_with_sessions_that_use_it(tmp_path):
    data_dir = tmp_path / "data"
    shared_url = "https://shared.example/page"
    shared_text = "Shared reference paragraph."
    _create_synthetic_session(
        data_dir, "sess-a", "Query A",
        [(shared_url, shared_text), ("https://only-a.example/doc", "Only A content.")],
        search_provider="brave", search_query="Query,   A!", search_query_norm="query a",
        robots_domain="only-a.example",
    )
    _create_synthetic_session(
        data_dir, "sess-b", "Query B",
        [(shared_url, shared_text), ("https://only-b.example/doc", "Only B content.")],
        search_provider="brave", search_query="Query B", search_query_norm="query b",
        robots_domain="only-b.example",
    )
    _create_synthetic_session(
        data_dir, "sess-c", "Query C",
        [("https://only-c.example/doc", "Only C content.")],
        search_provider="brave", search_query="Query C", search_query_norm="query c",
        robots_domain="only-c.example",
    )

    # Exporting A and B together exports the shared document exactly once and excludes C.
    ab_corpus = tmp_path / "corpus-ab"
    summary_ab = export_session_corpus(data_dir, ["sess-a", "sess-b"], ab_corpus)
    assert summary_ab.tables["sessions"] == 2
    assert summary_ab.tables["documents"] == 3  # shared + only-a + only-b (not only-c)
    assert summary_ab.tables["search_cache"] == 2
    assert summary_ab.tables["robots_cache"] == 2
    manifest = json.loads((ab_corpus / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scope"] == {"sessions": ["sess-a", "sess-b"]}
    assert all(b"Only C content." not in data for data in _files(ab_corpus).values())

    # Exporting C alone never includes the shared document or A/B caches.
    c_corpus = tmp_path / "corpus-c"
    summary_c = export_session_corpus(data_dir, ["sess-c"], c_corpus)
    assert summary_c.tables["sessions"] == 1
    assert summary_c.tables["documents"] == 1
    assert summary_c.tables["search_cache"] == 1
    assert summary_c.tables["robots_cache"] == 1
    assert all(b"Shared reference paragraph." not in data for data in _files(c_corpus).values())

    # Scoped corpus imports cleanly into an empty directory.
    rebuilt = tmp_path / "rebuilt-c"
    imported = import_corpus(c_corpus, rebuilt)
    assert imported.tables == summary_c.tables


def test_overwritten_cache_index_is_reconstructed_for_earlier_session(tmp_path):
    """If session B re-fetches a URL with new bytes and advances the shared
    cache_index row, session A's scoped export still carries a cache_index row
    pointing to session A's doc_hash."""
    data_dir = tmp_path / "data"
    url = "https://moving.example/stats"
    (hash_a,) = _create_synthetic_session(data_dir, "sess-a", "Q A", [(url, "Version 1 facts")])
    (hash_b,) = _create_synthetic_session(data_dir, "sess-b", "Q B", [(url, "Version 2 facts")])
    assert hash_a != hash_b

    corpus_a = tmp_path / "corpus-a"
    summary = export_session_corpus(data_dir, ["sess-a"], corpus_a)
    assert summary.tables["documents"] == 1
    assert summary.tables["cache_index"] == 1
    assert all(b"Version 2 facts" not in data for data in _files(corpus_a).values())

    rebuilt = tmp_path / "rebuilt-a"
    import_corpus(corpus_a, rebuilt)
    conn = open_db(rebuilt / "parsec.db")
    try:
        row = conn.execute(
            "SELECT doc_hash FROM cache_index WHERE cache_key=?", (ids.cache_key(url),)
        ).fetchone()
        assert row is not None and row["doc_hash"] == hash_a
    finally:
        conn.close()


def test_refresh_chain_parent_is_listed_and_included_only_when_requested(tmp_path):
    """A refreshed session references its parent via parent_session_id and
    refresh_of: excluded by default (and reported as non-replayable), included
    when include_parents=True."""
    data_dir = tmp_path / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    conn = open_db(data_dir / "parsec.db")
    parent_id = conn.execute("SELECT session_id FROM sessions").fetchone()["session_id"]
    conn.close()

    _create_synthetic_session(
        data_dir,
        f"{parent_id}-refresh-1",
        "Refreshed query",
        [("https://fresh.example/update", "Updated observation.")],
        parent_session_id=parent_id,
        refresh_of=parent_id,
    )
    _create_synthetic_session(
        data_dir,
        "unrelated-sibling",
        "Unrelated query",
        [("https://unrelated.example/page", "Unrelated secret.")],
    )

    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    try:
        without = session_closure(conn, blobs, [f"{parent_id}-refresh-1"], include_parents=False)
        assert without.sessions == (f"{parent_id}-refresh-1",)
        assert without.parents == (parent_id,)
        assert without.excluded_parents == (parent_id,)
        assert not without.replayable
        assert any(parent_id in issue for issue in without.replay_issues)

        with_parent = session_closure(conn, blobs, [f"{parent_id}-refresh-1"], include_parents=True)
        assert set(with_parent.sessions) == {parent_id, f"{parent_id}-refresh-1"}
        assert with_parent.parents == (parent_id,)
        assert with_parent.excluded_parents == ()
        assert with_parent.replayable
    finally:
        conn.close()

    # Export with include_parents=True includes the parent, excludes the unrelated sibling.
    corpus = tmp_path / "corpus-with-parent"
    summary = export_session_corpus(
        data_dir, [f"{parent_id}-refresh-1"], corpus, include_parents=True
    )
    assert summary.tables["sessions"] == 2
    assert all(b"Unrelated secret." not in data for data in _files(corpus).values())

    # Importing and replaying the included parent session succeeds.
    rebuilt = tmp_path / "rebuilt"
    import_corpus(corpus, rebuilt)
    rconn = open_db(rebuilt / "parsec.db")
    try:
        outcome = asyncio.run(
            run_replay(rconn, BlobStore(rebuilt / "blobs"), RealClock(), parent_id)
        )
        assert outcome.verified, outcome.first_divergence
    finally:
        rconn.close()


def test_interrupted_scoped_export_leaves_destination_unchanged(tmp_path, monkeypatch):
    from parsec.store import portable

    data_dir = tmp_path / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    conn = open_db(data_dir / "parsec.db")
    sid = conn.execute("SELECT session_id FROM sessions").fetchone()["session_id"]
    conn.close()

    corpus = tmp_path / "corpus"
    export_session_corpus(data_dir, [sid], corpus)
    before = _files(corpus)

    def boom(*args, **kwargs):
        raise OSError("simulated interruption mid-staging")

    monkeypatch.setattr(portable, "_copy_blobs", boom)
    with pytest.raises(OSError, match="simulated interruption"):
        export_session_corpus(data_dir, [sid], corpus, force=True)

    assert _files(corpus) == before
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".corpus")] == []


def test_eval_make_case_dry_run_previews_without_writing(tmp_path, capsys):
    data_dir = tmp_path / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    conn = open_db(data_dir / "parsec.db")
    sid = conn.execute("SELECT session_id FROM sessions").fetchone()["session_id"]
    conn.close()
    _create_synthetic_session(
        data_dir, "other-session", "Other", [("https://other.example/x", "Other text.")]
    )

    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}\n", encoding="utf-8")
    out_dir = tmp_path / "never-created"
    capsys.readouterr()

    code = cli.main(
        [
            "eval", "make-case", sid,
            "--data-dir", str(data_dir),
            "--fixtures", str(fixtures),
            "--out", str(out_dir),
            "--dry-run",
        ]
    )
    out = _plain(capsys.readouterr().out)
    assert code == cli.EXIT_OK
    assert not out_dir.exists()
    assert f"sessions (1): {sid}" in out
    assert "other-session" not in out
    for table in PORTABLE_TABLES:
        assert table in out
    assert "blobs:" in out
    assert "hosts:" in out
    assert "replay: yes" in out


def test_eval_export_case_full_archive_allows_multi_session_data(tmp_path, capsys):
    case_dir = tmp_path / "old-case"
    data_dir = case_dir / "data"
    assert cli.main(["demo", "--data-dir", str(data_dir)]) == cli.EXIT_OK
    _create_synthetic_session(
        data_dir, "second-session", "Second", [("https://second.example/p", "Second text.")]
    )
    capsys.readouterr()

    # Refused without --full-archive
    assert cli.main(["eval", "export-case", str(case_dir)]) == cli.EXIT_USAGE
    out = _plain(capsys.readouterr().out)
    assert "--full-archive" in out
    assert not (case_dir / "corpus").exists()

    # Allowed with --full-archive
    assert cli.main(["eval", "export-case", str(case_dir), "--full-archive"]) == cli.EXIT_OK
    assert (case_dir / "corpus" / "manifest.json").is_file()
    manifest = json.loads((case_dir / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tables"]["sessions"]["rows"] == 2
    assert "scope" not in manifest

    # And full-archive export_corpus() itself stays unchanged
    direct = tmp_path / "direct"
    export_corpus(data_dir, direct)
    assert _files(direct) == _files(case_dir / "corpus")


def test_make_case_from_session_requires_session_id_on_multi_session_db(tmp_path):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    _create_synthetic_session(data_dir, "s2", "Q2", [("https://b.example/2", "B2")])
    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="session_id is required"):
        make_case_from_session(data_dir, fixtures, tmp_path / "case", "c1", "Q1")
    assert not (tmp_path / "case").exists()

    # Passing session_id succeeds and exports only that session.
    make_case_from_session(data_dir, fixtures, tmp_path / "case", "c1", "Q1", session_id="s1")
    assert (tmp_path / "case" / "corpus" / "manifest.json").is_file()
    assert not (tmp_path / "case" / "data").exists()
    rebuilt = copy_corpus(tmp_path / "case", tmp_path / "work")
    conn = open_db(rebuilt / "parsec.db")
    try:
        sids = [r[0] for r in conn.execute("SELECT session_id FROM sessions").fetchall()]
        assert sids == ["s1"]
    finally:
        conn.close()


def test_scoped_export_errors_on_unknown_or_empty_sessions(tmp_path):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    with pytest.raises(PortableCorpusError, match="at least one"):
        export_session_corpus(data_dir, [], tmp_path / "empty")
    with pytest.raises(PortableCorpusError, match="unknown session"):
        export_session_corpus(data_dir, ["does-not-exist"], tmp_path / "missing")


def test_sha_shaped_free_text_does_not_pull_an_unrelated_blob(tmp_path):
    """Only declared `*_blob` fields are blob references: a query that happens
    to equal another session's blob SHA must not export that blob."""
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "secret", "Q", [("https://s.example/x", "Secret text.")])
    secret_sha = BlobStore(data_dir / "blobs").put("Secret text.")
    _create_synthetic_session(data_dir, "s1", secret_sha, [("https://a.example/1", "A1")])
    conn = open_db(data_dir / "parsec.db")
    try:
        EventLog(conn, RealClock()).append(
            "s1", "user", EventType.SESSION_STARTED, {"query": secret_sha}
        )
        closure = session_closure(conn, BlobStore(data_dir / "blobs"), ["s1"])
    finally:
        conn.close()
    assert secret_sha not in closure.blobs
    corpus = tmp_path / "corpus"
    export_session_corpus(data_dir, ["s1"], corpus)
    assert all(b"Secret text." not in data for data in _files(corpus).values())


def test_session_without_recorded_answer_is_not_replayable(tmp_path):
    data_dir = tmp_path / "data"
    conn = open_db(data_dir / "parsec.db")
    SessionStore(conn, RealClock()).create(RunConfig(session_id="fresh", query="Q"))
    conn.close()
    conn = open_db(data_dir / "parsec.db")
    try:
        closure = session_closure(conn, BlobStore(data_dir / "blobs"), ["fresh"])
    finally:
        conn.close()
    assert not closure.replayable
    assert any("no recorded answer" in issue for issue in closure.replay_issues)


def test_cache_index_rows_come_from_the_sessions_own_fetches(tmp_path):
    """Identical bytes fetched from different URLs share a doc_hash but not a
    cache key: B's export must not carry A's cache row (or A's URL in it)."""
    data_dir = tmp_path / "data"
    (hash_a,) = _create_synthetic_session(
        data_dir, "sess-a", "QA", [("https://mirror-a.example/p", "Same bytes.")]
    )
    conn = open_db(data_dir / "parsec.db")
    # B fetched the same bytes under its own URL; its cache row was later
    # overwritten, so the export synthesizes one from B's recorded fetch.
    b_url = "https://mirror-b.example/p"
    SessionStore(conn, RealClock()).create(RunConfig(session_id="sess-b", query="QB"))
    EventLog(conn, RealClock()).append(
        "sess-b",
        "tool:fetch",
        EventType.FETCH_PERFORMED,
        {"cache_key": ids.cache_key(b_url), "doc_hash": hash_a, "url": b_url, "mode": "record"},
    )
    conn.close()

    corpus = tmp_path / "corpus-b"
    summary = export_session_corpus(data_dir, ["sess-b"], corpus)
    assert summary.tables["cache_index"] == 1
    rows = [
        json.loads(line)
        for line in (corpus / "cache_index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(r["cache_key"], r["url"]) for r in rows] == [(ids.cache_key(b_url), b_url)]


def test_cache_row_with_another_document_is_replaced_not_reused(tmp_path):
    """A fetched X->D1 and Y->D2; B re-fetched X->D2. A's export must map X
    back to D1, although the live X row points at D2 (also in A's scope)."""
    data_dir = tmp_path / "data"
    x, y = "https://x.example/p", "https://y.example/p"
    hash_x1, hash_y2 = _create_synthetic_session(
        data_dir, "sess-a", "QA", [(x, "Version one."), (y, "Version two.")]
    )
    conn = open_db(data_dir / "parsec.db")
    clock = RealClock()
    SessionStore(conn, clock).create(RunConfig(session_id="sess-b", query="QB"))
    DocumentStore(conn, clock).cache_put(ids.cache_key(x), x, hash_y2, "record")
    conn.close()

    corpus = tmp_path / "corpus-a"
    export_session_corpus(data_dir, ["sess-a"], corpus)
    rows = {
        r["cache_key"]: r["doc_hash"]
        for r in map(json.loads, (corpus / "cache_index.jsonl").read_text().splitlines())
    }
    assert rows == {ids.cache_key(x): hash_x1, ids.cache_key(y): hash_y2}


def test_search_cache_replaced_by_later_run_is_reported_unverified(tmp_path):
    data_dir = tmp_path / "data"
    _create_synthetic_session(
        data_dir, "sess-a", "QA", [("https://a.example/1", "A1")],
        search_provider="brave", search_query="Query A", search_query_norm="query a",
    )
    conn = open_db(data_dir / "parsec.db")
    blobs = BlobStore(data_dir / "blobs")
    seen = [{"title": "sess-a", "url": "https://a.example/1", "snippet": "QA", "rank": 1}]
    full_blob = blobs.put(json.dumps({"query": "Query A", "hits": seen}))
    EventLog(conn, RealClock()).append(
        "sess-a",
        "tool:search_broad",
        EventType.TOOL_RESULT,
        {"tool_use_id": "tu-sess-a", "ok": True, "error": None, "full_blob": full_blob},
    )
    try:
        assert session_closure(conn, blobs, ["sess-a"]).replayable

        later = [{"title": "later", "url": "https://later.example", "snippet": "", "rank": 1}]
        conn.execute(
            "UPDATE search_cache SET response_json=? WHERE provider='brave' AND query_norm='query a'",
            (json.dumps(later),),
        )
        closure = session_closure(conn, blobs, ["sess-a"])
    finally:
        conn.close()
    assert not closure.replayable
    assert any("brave:query a" in issue for issue in closure.replay_issues)


def test_dry_run_on_missing_data_dir_creates_nothing(tmp_path, capsys):
    data_dir = tmp_path / "nowhere"
    code = cli.main(
        [
            "eval", "make-case", "s1",
            "--data-dir", str(data_dir),
            "--fixtures", str(tmp_path / "f.json"),
            "--out", str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert code == cli.EXIT_USAGE
    assert "no database" in _plain(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == []


def test_dry_run_leaves_the_database_and_blob_dir_untouched(tmp_path, capsys):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    shutil.rmtree(data_dir / "blobs")
    before = (data_dir / "parsec.db").read_bytes()
    code = cli.main(
        [
            "eval", "make-case", "s1",
            "--data-dir", str(data_dir),
            "--fixtures", str(tmp_path / "f.json"),
            "--out", str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert code == cli.EXIT_OK
    assert "replay: no" in _plain(capsys.readouterr().out)  # blobs are gone
    assert not (data_dir / "blobs").exists()
    # SQLite's own WAL sidecars aside, nothing is migrated or written.
    assert (data_dir / "parsec.db").read_bytes() == before


def test_make_case_refuses_destination_with_existing_database(tmp_path):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}\n", encoding="utf-8")
    case_dir = tmp_path / "case"
    _create_synthetic_session(case_dir / "data", "stale", "Old", [("https://o.example", "Old")])

    with pytest.raises(FileExistsError, match="already holds a database"):
        make_case_from_session(data_dir, fixtures, case_dir, "c1", "Q1", session_id="s1")
    assert not (case_dir / "corpus").exists()
    assert not (case_dir / "case.json").exists()


def test_failed_make_case_in_existing_dir_rolls_back_only_its_own_files(tmp_path):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "README.md").write_text("keep me\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        make_case_from_session(
            data_dir, tmp_path / "missing.json", case_dir, "c1", "Q1", session_id="s1"
        )
    assert sorted(p.name for p in case_dir.iterdir()) == ["README.md"]

    # A retry with the right fixture path now succeeds.
    fixtures = tmp_path / "queries.json"
    fixtures.write_text("{}\n", encoding="utf-8")
    make_case_from_session(data_dir, fixtures, case_dir, "c1", "Q1", session_id="s1")
    assert (case_dir / "case.json").is_file()


def test_failed_publish_restores_the_previous_corpus(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    corpus = tmp_path / "corpus"
    export_session_corpus(data_dir, ["s1"], corpus)
    before = _files(corpus)

    real_rename = Path.rename

    def failing_rename(self, target):
        if self.name == ".corpus.exporting":
            raise OSError("simulated rename failure")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        export_session_corpus(data_dir, ["s1"], corpus, force=True)

    assert _files(corpus) == before
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".corpus")] == []


def test_unscoped_export_counts_sessions_inside_its_own_snapshot(tmp_path, monkeypatch):
    """The multi-session guard runs in the export transaction, so a session
    committed after any earlier check still makes the export refuse."""
    from parsec.store.portable import MultipleSessionsError

    data_dir = tmp_path / "data"
    _create_synthetic_session(data_dir, "s1", "Q1", [("https://a.example/1", "A1")])
    _create_synthetic_session(data_dir, "s2", "Q2", [("https://b.example/2", "B2")])
    with pytest.raises(MultipleSessionsError, match="2 sessions"):
        export_corpus(data_dir, tmp_path / "corpus", full_archive=False)
    assert not (tmp_path / "corpus").exists()
    assert export_corpus(data_dir, tmp_path / "corpus").tables["sessions"] == 2
