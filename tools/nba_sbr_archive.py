#!/usr/bin/env python3
"""Second, independent NBA closing-line source: sportsbookreviewsonline.com season archives (2007-08 .. 2022-23).
Parses each season page's V/H row pairs into one record per game: date, teams, final scores, closing home spread
(home handicap, negative = home favoured), closing total, closing moneylines. Rows that cannot be parsed are
dropped and counted (never guessed). Writes atomically.

usage: nba_sbr_archive.py OUT_JSON
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba-odds-{a}-{b:02d}/"
UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def val(s):
    s = (s or "").strip().lower()
    if s in ("pk", "pick", "p"):
        return 0.0
    if s in ("", "nl", "-", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse(page, start_year):
    rows = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        cells = [html.unescape(re.sub("<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        if len(cells) >= 12 and cells[0].isdigit():
            rows.append(cells)
    games, bad = [], 0
    i = 0
    while i + 1 < len(rows):
        v, h = rows[i], rows[i + 1]
        if v[2] != "V" or h[2] != "H":
            # neutral-site games are marked N/N: first row = visitor by convention
            if v[2] == "N" and h[2] == "N":
                pass
            else:
                i += 1
                bad += 1
                continue
        mmdd = v[0].zfill(4)
        mon, day = int(mmdd[:2]), int(mmdd[2:])
        year = start_year if mon >= 8 else start_year + 1
        try:
            date = f"{year:04d}-{mon:02d}-{day:02d}"
            vf, hf = float(v[8]), float(h[8])
        except ValueError:
            i += 2
            bad += 1
            continue
        vc, hc = val(v[10]), val(h[10])
        home_line = total = None
        if vc is not None and hc is not None:
            if vc < hc:            # visitor row holds the spread -> visitor favoured
                home_line, total = vc, hc
            else:                  # home row holds the spread -> home favoured
                home_line, total = -hc, vc
            if total is not None and total < 100:   # implausible: both small -> unusable
                home_line = total = None
        rows_ok = {"date": date, "away_team": v[3], "home_team": h[3], "away_score": vf, "home_score": hf,
                   "neutral": v[2] == "N", "close_home_spread": home_line, "close_total": total,
                   "away_ml": val(v[11]), "home_ml": val(h[11])}
        games.append(rows_ok)
        i += 2
    return games, bad


def main():
    out = sys.argv[1]
    allg, report = [], {}
    for a in range(2007, 2023):
        url = BASE.format(a=a, b=(a + 1) % 100)
        page = fetch(url)
        if not page:
            report[f"{a}-{(a + 1) % 100:02d}"] = {"url": url, "error": "fetch failed"}
            continue
        g, bad = parse(page, a)
        for x in g:
            x["season"] = f"{a}-{(a + 1) % 100:02d}"
        allg += g
        report[f"{a}-{(a + 1) % 100:02d}"] = {"url": url, "games": len(g), "unparsed_rows": bad,
                                              "with_spread": sum(x["close_home_spread"] is not None for x in g),
                                              "with_total": sum(x["close_total"] is not None for x in g),
                                              "with_ml": sum(x["home_ml"] is not None and x["away_ml"] is not None for x in g)}
        print(a, report[f"{a}-{(a + 1) % 100:02d}"], flush=True)
        time.sleep(1.0)
    d = os.path.dirname(os.path.abspath(out))
    fd, tmp = tempfile.mkstemp(prefix=".sbr.", suffix=".json", dir=d)
    with os.fdopen(fd, "w") as fh:
        json.dump({"source": "sportsbookreviewsonline.com NBA scores & odds archives (closing lines)",
                   "convention": "close_home_spread = home handicap (negative = home favoured); moneylines American",
                   "generated_at": datetime.now(timezone.utc).isoformat(), "report": report, "games": allg}, fh)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
