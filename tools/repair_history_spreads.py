#!/usr/bin/env python3
"""Find history rows whose closing_spread is not a point spread and re-fetch it.

A value is rejected when it is not a half-point multiple or its magnitude is
larger than the largest final margin in the file (both data-derived checks;
American odds such as -110 fail them). Rejected rows are matched to cache
games by rebuilding the same features from the cache (date, nets, rest,
margin must all agree), then their closing spread is re-fetched from ESPN's
odds endpoint with retries. Rows that still have no valid spread after the
refresh are reported loudly and dropped from the rewritten file (they stay in
the backup); they are never kept with a wrong value.
"""
from __future__ import annotations

import argparse, csv, json, os, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_nba_history import FIELDS, build_rows, closing_spread  # noqa: E402


def valid_spread(v: float, bound: float) -> bool:
    return abs(v) <= bound and abs(v * 2 - round(v * 2)) < 1e-9


def key(r):
    return (r["date"], round(float(r["home_net"]), 2), round(float(r["away_net"]), 2),
            float(r["home_rest"]), float(r["away_rest"]), float(r["home_margin"]))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", nargs="+", required=True)
    p.add_argument("--history", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.history, newline="")))
    bound = max(abs(float(r["home_margin"])) for r in rows)
    bad = [i for i, r in enumerate(rows) if not valid_spread(float(r["closing_spread"]), bound)]
    games = []
    for c in a.cache:
        games.extend(json.load(open(c)))
    seen, uniq = set(), []
    for g in games:
        if g["id"] not in seen:
            seen.add(g["id"]); uniq.append(g)
    rebuilt = {}
    for r in build_rows(uniq):
        rebuilt.setdefault(key(r), []).append(r["id"])
    matched, unmatched = {}, []
    for i in bad:
        ids = rebuilt.get(key(rows[i]), [])
        (matched.__setitem__(i, ids[0]) if len(ids) == 1 else unmatched.append(i))
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        fetched = dict(zip(matched, ex.map(closing_spread, matched.values())))
    fixed, still_bad, providers = 0, list(unmatched), {}
    for i, (sp, prov) in fetched.items():
        if sp is not None and valid_spread(sp, bound):
            rows[i]["closing_spread"] = str(sp); fixed += 1
            providers[prov or "unknown"] = providers.get(prov or "unknown", 0) + 1
        else:
            still_bad.append(i)
    keep = [r for i, r in enumerate(rows) if i not in set(still_bad)]
    fd, tmp = tempfile.mkstemp(dir=str(Path(a.out).parent), suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in keep:
            w.writerow({k: r[k] for k in FIELDS})
    os.replace(tmp, a.out)
    summary = {"rows_in": len(rows), "invalid_spreads": len(bad), "matched_to_cache": len(matched),
               "refetched_valid": fixed, "dropped_still_invalid": len(still_bad), "providers": providers,
               "rows_out": len(keep), "margin_bound": bound}
    print(json.dumps(summary))
    if still_bad:
        print(f"ODIN_NBA_DATA_HEALTH_ALERT history rows without a valid closing spread after refresh: {len(still_bad)}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
