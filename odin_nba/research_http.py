"""Shared HTTP helpers for free public sports feeds (no paid odds APIs)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 ODIN-LineForge-NBA-research"}

# Only these hosts may be fetched. Blocks file://, SSRF to LAN, and poisoned $ref URLs.
ALLOWED_HOSTS = frozenset(
    {
        "site.api.espn.com",
        "sports.core.api.espn.com",
        "lm-api-reads.fantasy.espn.com",
        "fantasy.espn.com",
        "www.covers.com",
        "covers.com",
        "api.actionnetwork.com",
        "theoddsgap.com",
    }
)


def assert_safe_url(url: str) -> str:
    """Raise ValueError unless url is https to an allowlisted host."""
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("empty url")
    # ESPN $ref sometimes returns http:// — upgrade and still require host allowlist.
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"blocked scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"blocked host: {host!r}")
    if parsed.username or parsed.password:
        raise ValueError("blocked url credentials")
    # Force https for allowlisted hosts
    safe = urllib.parse.urlunparse(("https", parsed.netloc, parsed.path, "", parsed.query, ""))
    return safe


def get_json(url: str, retries: int = 3, timeout: float = 45.0) -> dict | list | None:
    try:
        url = assert_safe_url(url)
    except ValueError as exc:
        print(f"research_http blocked: {exc}", flush=True)
        return None
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                # Reject redirects that escape allowlist
                final = assert_safe_url(resp.geturl())
                if final != url and urllib.parse.urlparse(final).hostname not in ALLOWED_HOSTS:
                    raise ValueError(f"redirect escaped allowlist: {final}")
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 400):
                return None
            last = exc
            time.sleep(0.35 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.35 * (attempt + 1))
    if last:
        print(f"research_http warn: {url} -> {last}", flush=True)
    return None


def get_text(url: str, retries: int = 2, timeout: float = 45.0) -> str | None:
    try:
        url = assert_safe_url(url)
    except ValueError as exc:
        print(f"research_http blocked: {exc}", flush=True)
        return None
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                assert_safe_url(resp.geturl())
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.35 * (attempt + 1))
    if last:
        print(f"research_http warn: {url} -> {last}", flush=True)
    return None
