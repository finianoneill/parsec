"""Terminal formatting, stdin steering reader, and editor handoff helpers."""

from __future__ import annotations

import json
import os
import re
import select
import sys
import threading
from pathlib import Path

from rich.markup import escape
from rich.text import Text

import parsec.cli as cli
from parsec.loop.status import shortfall
from parsec.store.coverage import CoverageLedger
from parsec.store.event_log import EventLog

# A bracketed citation group ([premise:...] / [finding:...], possibly several
# comma-separated) or a [narrative] tag, as the writer emits them.
_CITATION_TAG_RE = re.compile(
    r"\[(?:\s*(?:premise|finding):[0-9a-f]{16}\s*,?)+\]|\[narrative\]"
)


def display_answer(answer: str) -> Text:
    """Answer text prepared for the terminal: citation tags stripped and the
    whitespace they leave before punctuation closed up. Returned as Text so
    printing is markup-safe — previously Rich happened to eat the tags as
    unknown markup, which also meant any bracketed text in an answer could
    style or break the output."""
    text = _CITATION_TAG_RE.sub("", answer)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return Text(text)


class SteeringReader:
    """Reads steering lines from stdin only while a run is in flight.

    Polls with select() instead of blocking in a read so stop() can end the
    thread at run completion — a reader left blocked on stdin would race the
    interactive shell's readline for every later keystroke.
    """

    _POLL_SECONDS = 0.2

    def __init__(self, on_line, stdin=None):
        self._on_line = on_line
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2 * self._POLL_SECONDS)

    def _read(self) -> None:
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([self._stdin], [], [], self._POLL_SECONDS)
                if not ready:
                    continue
                line = self._stdin.readline()
                if not line:  # EOF
                    return
                text = line.strip()
                if text:
                    self._on_line(text)
        except (ValueError, OSError):
            pass


def format_coverage(rows: list[dict]) -> tuple[str, str]:
    """(summary, detail) for the run footer. The summary is the count, plus
    the commonest cause when a planned subquestion went unanswered:
    "coverage 1/4 answered (turn cap)". The detail is the per-row line
    carrying the ledger's recorded reason on every row that did not end
    answered — "sq-1 partial — subagent turn cap (9) reached before
    submit_report" says what a bare "partial" never did."""
    answered = sum(1 for r in rows if r["status"] == "answered")
    summary = f"coverage {answered}/{len(rows)} answered"
    cause = shortfall(rows)
    if cause:
        # Why the question was not fully answered, next to the status it
        # explains: "partial · coverage 0/3 answered (turn cap)".
        summary += f" ({cause})"
    parts = []
    for r in sorted(rows, key=lambda r: r["sq_id"]):
        part = f"{r['sq_id']} {r['status']}"
        if r["status"] != "answered" and r.get("reason"):
            part += f" — {escape(r['reason'])}"
        parts.append(part)
    return summary, "coverage: " + " · ".join(parts)


def _coverage_rows(conn, clock, session_id: str) -> list[dict]:
    return [dict(r) for r in CoverageLedger(conn, EventLog(conn, clock)).all(session_id)]


def _warn_version_skew(row) -> None:
    """Recordings only replay byte-identically against the code that produced
    them — on a version mismatch, skew is the first thing to suspect."""
    from parsec import __version__

    recorded = json.loads(row["config_json"]).get("parsec_version")
    if recorded != __version__:
        cli.console.print(
            f"[yellow]session recorded by parsec {recorded or '(unstamped, pre-0.1.0)'}, "
            f"current is {__version__} — a divergence may be version skew, not corruption[/yellow]"
        )


def compose_in_editor(initial: str = "") -> str | None:
    """Open $VISUAL/$EDITOR on a temp file seeded with `initial`; return the
    saved text (stripped), or None on abort/empty."""
    import shlex
    import subprocess
    import tempfile

    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    fd, path = tempfile.mkstemp(suffix=".md", prefix="parsec-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(initial)
        code = subprocess.call([*shlex.split(editor), path])
        text = Path(path).read_text(encoding="utf-8").strip()
    finally:
        os.unlink(path)
    return text if code == 0 and text else None


def render_brief_for_editor(brief) -> str:
    questions = "".join(f"- {q}\n" for q in brief.questions)
    return (
        "<!-- Edit the research brief below, then save and quit to submit it\n"
        "     as one brief-edit steering message. Quit without saving (or save\n"
        "     empty) to abort the edit and keep waiting at the gate. -->\n\n"
        f"## Scope\n{brief.scope or '(none)'}\n\n"
        f"## Effort\n{brief.effort}\n\n"
        f"## Subquestions\n{questions}"
    )


def handle_steer_line(loop, text: str) -> None:
    """One stdin line during a live run. At the brief gate, `edit` opens
    $EDITOR seeded with the proposed brief; the saved text is what gets
    steered (and recorded), so replay semantics are untouched."""
    brief = getattr(loop, "current_brief", None)
    if text.lower() == "edit" and brief is not None:
        edited = compose_in_editor(render_brief_for_editor(brief))
        if edited:
            loop.steer(edited)
        else:
            cli.console.print("[dim]edit aborted; still at the brief gate[/dim]")
        return
    loop.steer(text)
