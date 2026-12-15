"""Network safety guards for web-facing HTTP fetches (SSRF, redirects, size, total timeout).

Shared by `Fetcher` and `RobotsPolicy` so every outbound HTTP hop — initial
request, redirect target, and robots.txt lookup — obeys the same rules:
  - only `http` and `https` schemes, with no embedded credentials;
  - no loopback, private (RFC 1918 / ULA), link-local (including cloud metadata
    169.254.169.254), CGNAT, multicast, reserved or unspecified IPs, checked on
    both literals and DNS resolutions;
  - manual redirect traversal with a hop cap, re-validating every hop;
  - streaming reads bounded by a hard byte cap;
  - a single total wall-clock timeout covering all hops and body reads, not
    only per-socket-read inactivity.
"""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import socket
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from parsec.errors import ResponseTooLarge, UnsafeURL

ALLOWED_SCHEMES = frozenset({"http", "https"})
BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

MAX_REDIRECTS = 5
MAX_FETCH_BYTES = 10 * 1024 * 1024   # 10 MiB hard cap for fetched pages
MAX_ROBOTS_BYTES = 500 * 1024        # 500 KiB per RFC 9309 §2.5

HostResolver = Callable[[str], Sequence[str] | Awaitable[Sequence[str]]]
BeforeHop = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class SafeResponse:
    url: str
    status_code: int
    headers: httpx.Headers
    content: bytes


def is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only for globally routable unicast addresses."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


async def _resolve_host(
    host: str, port: int, resolver: HostResolver | None
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    if resolver is not None:
        raw = resolver(host)
        addrs = await raw if inspect.isawaitable(raw) else raw
        ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
        for addr in addrs:
            try:
                ips.append(ipaddress.ip_address(addr))
            except ValueError as exc:
                raise UnsafeURL(f"invalid resolved IP {addr!r} for host {host!r}") from exc
        return ips

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise UnsafeURL(f"could not resolve host {host!r}: {exc}") from exc

    ips = []
    seen: set[str] = set()
    for _family, _type, _proto, _canon, sockaddr in infos:
        addr = str(sockaddr[0])
        if addr in seen:
            continue
        seen.add(addr)
        # Strip IPv6 scope IDs (e.g. fe80::1%en0) before parsing.
        ips.append(ipaddress.ip_address(addr.split("%", 1)[0]))
    return ips


async def validate_target_url(
    url: str,
    *,
    resolve: bool = True,
    resolver: HostResolver | None = None,
) -> str:
    """Validate that `url` is a safe public http(s) target. Raises `UnsafeURL`
    on disallowed schemes, local hostnames, or non-public IP addresses."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeURL(f"disallowed URL scheme {parts.scheme!r}; only http and https are allowed")
    if parts.username is not None or parts.password is not None:
        raise UnsafeURL("URLs with embedded credentials are not allowed")
    hostname = parts.hostname
    if not hostname:
        raise UnsafeURL(f"URL has no host: {url!r}")
    host = hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(BLOCKED_HOST_SUFFIXES):
        raise UnsafeURL(f"blocked local host: {host!r}")

    # Check IP literals unconditionally (even under mock transports).
    try:
        literal_ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not is_public_ip(literal_ip):
            raise UnsafeURL(f"blocked non-public IP address: {literal_ip}")
        return url

    if resolver is not None or resolve:
        port = parts.port or (443 if scheme == "https" else 80)
        resolved = await _resolve_host(host, port, resolver)
        if not resolved:
            raise UnsafeURL(f"host {host!r} resolved to no addresses")
        for ip in resolved:
            if not is_public_ip(ip):
                raise UnsafeURL(f"host {host!r} resolves to non-public IP address {ip}")
    return url


async def safe_get(
    url: str,
    *,
    headers: dict[str, str],
    max_bytes: int,
    total_timeout_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: HostResolver | None = None,
    max_redirects: int = MAX_REDIRECTS,
    truncate_at_limit: bool = False,
    before_hop: BeforeHop | None = None,
) -> SafeResponse:
    """Execute a bounded GET with per-hop SSRF validation, manual redirect
    following, streaming byte cap, and a single total wall-clock timeout."""
    resolve_dns = transport is None
    current_url = url

    async with asyncio.timeout(total_timeout_s):
        async with httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            timeout=httpx.Timeout(total_timeout_s),
            headers=headers,
        ) as client:
            for hop in range(max_redirects + 1):
                await validate_target_url(current_url, resolve=resolve_dns, resolver=resolver)
                if before_hop is not None:
                    await before_hop(current_url)

                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in REDIRECT_STATUSES and "location" in resp.headers:
                        if hop >= max_redirects:
                            raise UnsafeURL(f"too many redirects (>{max_redirects}) for {url}")
                        current_url = urljoin(current_url, resp.headers["location"])
                        continue

                    if not truncate_at_limit:
                        raw_cl = resp.headers.get("content-length")
                        if raw_cl is not None:
                            try:
                                declared = int(raw_cl)
                            except ValueError:
                                declared = -1
                            if declared > max_bytes:
                                raise ResponseTooLarge(
                                    f"response Content-Length ({declared} bytes) exceeds limit "
                                    f"of {max_bytes} bytes for {current_url}"
                                )

                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if len(buf) + len(chunk) > max_bytes:
                            if truncate_at_limit:
                                buf.extend(chunk[: max_bytes - len(buf)])
                                break
                            raise ResponseTooLarge(
                                f"response body exceeded limit of {max_bytes} bytes for {current_url}"
                            )
                        buf.extend(chunk)

                    return SafeResponse(
                        url=current_url,
                        status_code=resp.status_code,
                        headers=resp.headers,
                        content=bytes(buf),
                    )

    raise UnsafeURL(f"too many redirects (>{max_redirects}) for {url}")
