"""Shared HTTP helpers for free public sports feeds (no paid odds APIs)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 ODIN-LineForge-NBA-research"}


def get_json(url: str, retries: int = 3, timeout: float = 45.0) -> dict | list | None:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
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
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.35 * (attempt + 1))
    if last:
        print(f"research_http warn: {url} -> {last}", flush=True)
    return None
