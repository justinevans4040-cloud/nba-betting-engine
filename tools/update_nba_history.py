#!/usr/bin/env python3
"""Extend the NBA game cache and calibration history with completed games.

Pulls completed regular-season games from ESPN's public scoreboard plus the
priority-1 sportsbook closing spread for each game, merges them with the
existing schedule cache, and rebuilds history rows for the new games using
the same feature definitions as past_games.csv:
  home_net/away_net = mean margin over each team's previous 20 games (strictly
  before the game date), rest = days since last game minus 1 capped 0..5
  (3.0 when no prior game), injury_net/news_net = 0 (not stored historically),
  closing_spread = home line, home_margin = home - away score.

Writes to --out-dir (atomic replace). With --out-dir equal to the data root it
updates the live cache/history in place; only games not already in the cache
are appended, so reruns are idempotent. --start auto = last cached date - 3d.
"""
from __future__ import annotations

import argparse, csv, json, sys, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}&limit=50"
ODDS = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{e}/competitions/{e}/odds"
TEAMS = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
FIELDS = ["date", "home_net", "away_net", "home_rest", "away_rest", "injury_net", "news_net", "closing_spread", "home_margin"]


def get(url, attempts=4):
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "odin-nba-history/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as exc:  # noqa: BLE001
            if i == attempts - 1:
                print(f"WARN {url}: {type(exc).__name__}", file=sys.stderr)
                return None
            time.sleep(1.5 * (i + 1))


def day_games(d: date):
    data = get(SB.format(d=d.strftime("%Y%m%d"))) or {}
    out = []
    for ev in data.get("events") or []:
        season = ev.get("season") or {}
        if int(season.get("type") or 0) != 2:
            continue
        comp = (ev.get("competitions") or [{}])[0]
        if not ((comp.get("status") or {}).get("type") or {}).get("completed"):
            continue
        h = next((c for c in comp.get("competitors") or [] if c.get("homeAway") == "home"), None)
        a = next((c for c in comp.get("competitors") or [] if c.get("homeAway") == "away"), None)
        if not h or not a:
            continue
        try:
            hs, as_ = float(h["score"]), float(a["score"])
        except (KeyError, TypeError, ValueError):
            continue
        # Existing cache stores the UTC calendar date of tip-off; keep that.
        out.append({
            "id": str(ev["id"]), "date": str(ev.get("date") or d.isoformat())[:10],
            "home_id": str(h["team"]["id"]), "away_id": str(a["team"]["id"]),
            "home_abbr": h["team"]["abbreviation"], "away_abbr": a["team"]["abbreviation"],
            "home_score": hs, "away_score": as_, "home_margin": hs - as_,
            "season": int(season.get("year") or 0),
        })
    return out


def franchise_ids():
    """ESPN ids of the league's franchises. All-Star and other exhibition
    teams (STARS, WORLD, STRIPES, ...) are not in this list. Empty on failure."""
    data = get(TEAMS) or {}
    return {str((t.get("team") or {}).get("id")) for s in data.get("sports") or [] for lg in s.get("leagues") or []
            for t in lg.get("teams") or [] if (t.get("team") or {}).get("id") is not None}


def mark_exhibitions(games, ids):
    """Flag games involving a non-franchise team. They have no betting market,
    so they are excluded from spread retries and from history (kept in the
    cache, never deleted). Returns the number newly flagged."""
    if not ids:
        return 0
    n = 0
    for g in games:
        ex = str(g.get("home_id")) not in ids or str(g.get("away_id")) not in ids
        if ex and not g.get("exhibition"):
            g["exhibition"] = True; n += 1
    return n


def closing_spread(event_id):
    data = get(ODDS.format(e=event_id)) or {}
    items = sorted(data.get("items") or [], key=lambda x: (x.get("provider") or {}).get("priority", 99))
    for it in items:
        if "live" in str((it.get("provider") or {}).get("name") or "").lower():
            continue  # in-game lines are not closing lines
        sp = it.get("spread")
        close = ((it.get("homeTeamOdds") or {}).get("close") or {}).get("pointSpread") or {}
        val = close.get("american")
        try:
            if val not in (None, "", "EVEN", "PK"):
                return float(val), (it.get("provider") or {}).get("name")
            if val in ("EVEN", "PK"):
                return 0.0, (it.get("provider") or {}).get("name")
        except ValueError:
            pass
        if isinstance(sp, (int, float)):
            return float(sp), (it.get("provider") or {}).get("name")
    return None, None


def rest_before(prior_dates, d):
    if not prior_dates:
        return 3.0
    gap = (datetime.strptime(d, "%Y-%m-%d") - datetime.strptime(prior_dates[-1], "%Y-%m-%d")).days - 1
    return float(max(0, min(gap, 5)))


def build_rows(games, only_ids=None, window=20):
    games = sorted(games, key=lambda g: (g["date"], g["id"]))
    hist = defaultdict(list)  # abbr -> [(date, margin)]
    rows = []
    i = 0
    while i < len(games):
        d = games[i]["date"]
        same = [g for g in games[i:] if g["date"] == d]
        for g in same:
            if only_ids is None or g["id"] in only_ids:
                hp = [x for x in hist[g["home_abbr"]] if x[0] < d][-window:]
                ap = [x for x in hist[g["away_abbr"]] if x[0] < d][-window:]
                hn = round(sum(m for _, m in hp) / len(hp), 4) if hp else 0.0
                an = round(sum(m for _, m in ap) / len(ap), 4) if ap else 0.0
                rows.append({"id": g["id"], "date": d, "home_net": hn, "away_net": an,
                             "home_rest": rest_before([x[0] for x in hp], d),
                             "away_rest": rest_before([x[0] for x in ap], d),
                             "injury_net": 0.0, "news_net": 0.0,
                             "closing_spread": g.get("closing_spread"), "home_margin": g["home_margin"]})
        for g in same:
            hist[g["home_abbr"]].append((d, g["home_margin"]))
            hist[g["away_abbr"]].append((d, -g["home_margin"]))
        i += len(same)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--history", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--start", default="auto")
    p.add_argument("--cache-name", default="schedule-cache-current.json")
    p.add_argument("--end", default=None, help="inclusive; default today (only completed games are taken)")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    old = json.load(open(a.cache))
    old_ids = {str(g["id"]) for g in old}
    if a.verify_only:
        # Reproduce existing history rows from the cache to prove feature parity.
        rows = build_rows(old)
        with open(a.history) as f:
            hist = list(csv.DictReader(f))
        n = min(len(rows), len(hist)); bad = 0
        for r, h in zip(rows, hist):
            for k in ("home_net", "away_net", "home_rest", "away_rest", "home_margin"):
                if abs(float(r[k]) - float(h[k])) > 1e-3:
                    bad += 1; break
        print(json.dumps({"cache_games": len(old), "history_rows": len(hist), "compared": n, "mismatched_rows": bad}))
        return
    if a.start == "auto":
        start = date.fromisoformat(max(str(g["date"]) for g in old)) - timedelta(days=3)
    else:
        start = date.fromisoformat(a.start)
    # Today is included so games that finished before an evening run settle
    # that night instead of waiting for the next morning (day_games keeps
    # completed games only).
    end = date.fromisoformat(a.end) if a.end else date.today()
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(6) as ex:
        new = [g for lst in ex.map(day_games, days) for g in lst if g["id"] not in old_ids]
    with ThreadPoolExecutor(6) as ex:
        spreads = list(ex.map(closing_spread, [g["id"] for g in new]))
    providers = defaultdict(int)
    ids = franchise_ids()
    flagged = mark_exhibitions(old + new, ids)
    for g, (sp, prov) in zip(new, spreads):
        g["closing_spread"] = sp; providers[prov or "none"] += 1
    # Games cached earlier without a usable closing spread are re-fetched every
    # run (refresh, never silently skip) and join the history once fixed.
    bound = max(abs(float(g["home_margin"])) for g in old + new)
    def _spread_ok(v):  # a point spread: half-point steps, no larger than any final margin seen
        return v is not None and abs(float(v)) <= bound and abs(float(v) * 2 - round(float(v) * 2)) < 1e-9
    retry = [g for g in old if "closing_spread" in g and not g.get("exhibition") and not _spread_ok(g["closing_spread"])]
    if retry:
        with ThreadPoolExecutor(6) as ex:
            again = list(ex.map(closing_spread, [g["id"] for g in retry]))
        for g, (sp, prov) in zip(retry, again):
            g["closing_spread"] = sp; providers[f"retry:{prov or 'none'}"] += 1
    fixed_ids = {g["id"] for g in retry if _spread_ok(g["closing_spread"])}
    merged = old + new
    import os
    os.makedirs(a.out_dir, exist_ok=True)
    def atomic(path, text):
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    atomic(f"{a.out_dir}/{a.cache_name}", json.dumps(merged))
    new_ids = {g["id"] for g in new} | fixed_ids
    exhibition_ids = {g["id"] for g in merged if g.get("exhibition")}
    rows = [r for r in build_rows(merged, new_ids - exhibition_ids) if _spread_ok(r["closing_spread"])]
    with open(a.history) as f:
        base = f.read().rstrip("\n") + "\n"
    import io
    buf = io.StringIO()
    buf.write(base)
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    for r in rows:
        w.writerow(r)
    atomic(f"{a.out_dir}/past_games.csv", buf.getvalue())
    by_season = defaultdict(int)
    for g in new:
        by_season[g["season"]] += 1
    summary = {"new_games": len(new), "by_season": dict(by_season), "new_history_rows": len(rows),
               "missing_spread": sum(1 for g in new if g["closing_spread"] is None),
               "spread_providers": dict(providers), "first": min((g["date"] for g in new), default=None),
               "last": max((g["date"] for g in new), default=None), "cache_total": len(merged)}
    summary["spread_retry"] = {"retried": len(retry), "fixed": len(fixed_ids)}
    summary["exhibition_games"] = {"flagged_this_run": flagged, "total": len(exhibition_ids),
                                   "franchise_list_ok": bool(ids)}
    still = [g["id"] for g in merged if "closing_spread" in g and not g.get("exhibition")
             and not _spread_ok(g["closing_spread"])]
    summary["games_without_valid_spread"] = len(still)
    if still:
        print(f"ODIN_NBA_DATA_HEALTH_ALERT {len(still)} completed games still have no valid closing spread "
              "(re-fetched again next run)", file=sys.stderr)
    summary["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    atomic(f"{a.out_dir}/history-update-summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
