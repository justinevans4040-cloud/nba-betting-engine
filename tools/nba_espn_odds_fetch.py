#!/usr/bin/env python3
"""Fetch ESPN historical NBA odds (spread, total, moneyline with prices) for every game in the engine's
schedule cache. Read-only against the engine; writes an incremental JSONL (resumable) and, at the end, an
atomic JSON snapshot. Live/in-game providers are dropped (they are not pregame lines). Missing = absent, never imputed.

usage: nba_espn_odds_fetch.py SCHEDULE_JSON OUT_JSONL OUT_JSON [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

ODDS = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}/odds?limit=50"
UA = {"User-Agent": "Mozilla/5.0 (odin-history-backfill)"}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"_status": 404}
            time.sleep(1.5 * (i + 1))
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def num(v):
    if v in (None, ""):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().upper()
    if s in ("EVEN", "EV"):
        return 100.0
    if s in ("PK", "PICK"):
        return 0.0
    try:
        return float(s.replace("O", "").replace("U", ""))
    except ValueError:
        return None


def slim(it):
    p = it.get("provider") or {}
    h, a = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
    def phase(d, key):
        x = (d.get(key) or {})
        return {"point_spread": num((x.get("pointSpread") or {}).get("american")),
                "spread_price": num((x.get("spread") or {}).get("american")),
                "moneyline": num((x.get("moneyLine") or {}).get("american"))}
    tot = {}
    for key in ("open", "current", "close"):
        x = it.get(key) or {}
        tot[key] = {"total": num((x.get("total") or {}).get("american")),
                    "over": num((x.get("over") or {}).get("american")),
                    "under": num((x.get("under") or {}).get("american"))}
    return {"provider": p.get("name"), "provider_id": p.get("id"), "priority": p.get("priority"),
            "details": it.get("details"), "spread": num(it.get("spread")), "over_under": num(it.get("overUnder")),
            "over_odds": num(it.get("overOdds")), "under_odds": num(it.get("underOdds")),
            "home_ml": num(h.get("moneyLine")), "away_ml": num(a.get("moneyLine")),
            "home_spread_odds": num(h.get("spreadOdds")), "away_spread_odds": num(a.get("spreadOdds")),
            "home_favorite": h.get("favorite"),
            "home": {k: phase(h, k) for k in ("open", "current", "close")},
            "away": {k: phase(a, k) for k in ("open", "current", "close")},
            "totals": tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule")
    ap.add_argument("out_jsonl")
    ap.add_argument("out_json")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    games = json.load(open(a.schedule))
    done = set()
    if os.path.exists(a.out_jsonl):
        for line in open(a.out_jsonl):
            try:
                r = json.loads(line)
                if r.get("status") in ("ok", "404"):
                    done.add(r["id"])
            except Exception:
                pass
    todo = [g for g in games if g.get("id") and g["id"] not in done and g.get("home_score") is not None]
    print("total", len(games), "done", len(done), "todo", len(todo), flush=True)
    lock = threading.Lock()
    out = open(a.out_jsonl, "a")
    cnt = [0]

    def work(g):
        d = get(ODDS.format(e=g["id"]))
        if d is None:
            rec = {"id": g["id"], "status": "error"}
        elif d.get("_status") == 404:
            rec = {"id": g["id"], "status": "404"}
        else:
            items = [slim(it) for it in d.get("items") or []]
            items = [x for x in items if "live" not in str(x["provider"] or "").lower()]
            rec = {"id": g["id"], "date": g["date"], "home": g["home_abbr"], "away": g["away_abbr"], "status": "ok",
                   "fetched_at": datetime.now(timezone.utc).isoformat(), "items": items}
        with lock:
            out.write(json.dumps(rec) + "\n")
            cnt[0] += 1
            if cnt[0] % 250 == 0:
                out.flush()
                print("progress", cnt[0], flush=True)
        time.sleep(0.15)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    out.close()
    recs = {}
    for line in open(a.out_jsonl):
        r = json.loads(line)
        if r.get("status") == "ok" or r["id"] not in recs:
            recs[r["id"]] = r
    d = os.path.dirname(os.path.abspath(a.out_json))
    fd, tmp = tempfile.mkstemp(prefix=".espn_odds.", suffix=".json", dir=d)
    with os.fdopen(fd, "w") as fh:
        json.dump({"source": "ESPN core API competitions/{id}/odds (non-live providers)",
                   "generated_at": datetime.now(timezone.utc).isoformat(), "games": recs}, fh)
    os.replace(tmp, a.out_json)
    st = {}
    for r in recs.values():
        st[r["status"]] = st.get(r["status"], 0) + 1
    print("finished", st, flush=True)


if __name__ == "__main__":
    main()
