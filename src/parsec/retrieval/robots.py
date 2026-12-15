"""Robots policy (Politeness 2.0, RFC 9309).

Identity-honest fetching: robots.txt is fetched once per domain (cached in
the DB with a TTL), parsed for our specific agent and for RSL `License:`
directives (Really Simple Licensing, 1.0 Dec 2025 — machine-readable
licensing terms embedded in robots.txt). A disallow is a typed outcome,
not an error, and licensed content is surfaced — never circumvented.

RFC 9309 status handling:
  - 2xx: parse up to 500 KiB and cache;
  - 4xx (unavailable, e.g. 404/410): treat as allow and cache;
  - 5xx or unreachable (network/timeout error): treat as full disallow and
    do not cache, so recovery is observed on the next check.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from parsec.config import Clock
from parsec.retrieval.net import (
    MAX_ROBOTS_BYTES,
    HostResolver,
    safe_get,
    validate_target_url,
)

ROBOTS_TIMEOUT_S = 10.0


class RobotsDecision:
    __slots__ = ("allowed", "license_url")

    def __init__(self, allowed: bool, license_url: str | None = None):
        self.allowed = allowed
        self.license_url = license_url


class RobotsPolicy:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        user_agent: str,
        ttl_s: int = 24 * 3600,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: HostResolver | None = None,
        timeout_s: float = ROBOTS_TIMEOUT_S,
        max_bytes: int = MAX_ROBOTS_BYTES,
    ):
        self.conn = conn
        self.clock = clock
        self.user_agent = user_agent
        self.ttl_s = ttl_s
        self._transport = transport
        self._resolver = resolver
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes

    async def check(self, url: str) -> RobotsDecision:
        await validate_target_url(
            url, resolve=self._transport is None, resolver=self._resolver
        )
        parts = urlsplit(url)
        domain = parts.netloc.lower()
        robots_txt = await self._robots_txt(parts.scheme.lower(), domain)
        if robots_txt is None:
            # RFC 9309 §2.3.1.4: 5xx or unreachable robots.txt means full disallow.
            return RobotsDecision(False, None)
        license_url = _parse_rsl_license(robots_txt)
        if not robots_txt.strip():
            return RobotsDecision(True, license_url)
        parser = RobotFileParser()
        parser.parse(robots_txt.splitlines())
        # match on the product token (before the slash), per convention
        agent_token = self.user_agent.split("/")[0]
        return RobotsDecision(parser.can_fetch(agent_token, url), license_url)

    async def _robots_txt(self, scheme: str, domain: str) -> str | None:
        row = self.conn.execute(
            "SELECT fetched_ts, robots_txt FROM robots_cache WHERE domain=?", (domain,)
        ).fetchone()
        if row is not None and self._fresh(row["fetched_ts"]):
            return str(row["robots_txt"])
        robots_url = f"{scheme}://{domain}/robots.txt"
        try:
            resp = await safe_get(
                robots_url,
                headers={"User-Agent": self.user_agent},
                max_bytes=self.max_bytes,
                total_timeout_s=self.timeout_s,
                transport=self._transport,
                resolver=self._resolver,
                truncate_at_limit=True,
            )
        except (httpx.HTTPError, TimeoutError, OSError):
            return None

        if 200 <= resp.status_code < 300:
            text = resp.content.decode("utf-8", errors="replace")
        elif 400 <= resp.status_code < 500:
            # RFC 9309 §2.3.1.3: 4xx ("unavailable") implies no restrictions.
            text = ""
        else:
            # RFC 9309 §2.3.1.4: 5xx or unexpected status implies full disallow;
            # never cache the transient failure.
            return None

        self.conn.execute(
            "INSERT OR REPLACE INTO robots_cache (domain, fetched_ts, robots_txt) VALUES (?,?,?)",
            (domain, self.clock.now_iso(), text),
        )
        return text

    def _fresh(self, fetched_ts: str) -> bool:
        try:
            fetched = datetime.fromisoformat(fetched_ts)
            now = datetime.fromisoformat(self.clock.now_iso())
        except ValueError:
            return False
        return (now - fetched).total_seconds() < self.ttl_s


def _parse_rsl_license(robots_txt: str) -> str | None:
    for line in robots_txt.splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() == "license" and value.strip():
            return value.strip()
    return None
