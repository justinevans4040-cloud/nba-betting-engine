#!/usr/bin/env bash
set -euo pipefail
ROOT="$HOME/.local/share/odin-lineforge-nba"
APP="$ROOT/app"
PY="$ROOT/venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
ENV_FILE="$HOME/.config/odin-lineforge-nba/odin.env"
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
export PYTHONPATH="$APP"
# ESPN keys the NBA slate by US Eastern date; a UTC date skips tonight's games
# for every run after 16:00 PT.
TODAY="$(TZ=America/New_York date +%Y%m%d)"
LOG="$ROOT/data/logs/research-$(date -u +%Y%m%d).log"
HIST="${ODIN_NBA_HISTORY:-$ROOT/data/past_games.csv}"
{
  echo "== odin-nba research $TODAY =="
  if [ -f "$ROOT/data/schedule-cache-current.json" ]; then
    "$PY" "$ROOT/tools/update_nba_history.py" --cache "$ROOT/data/schedule-cache-current.json" \
      --history "$HIST" --out-dir "$ROOT/data" --start auto || echo "WARN history update failed; using existing history"
  fi
  "$PY" "$ROOT/tools/nba_learning.py" settle --data-root "$ROOT/data" --history "$HIST" || echo "ODIN_NBA_HEALTH_ALERT settle failed"
  "$PY" "$ROOT/tools/nba_learning.py" gates --data-root "$ROOT/data" --history "$HIST" || echo "ODIN_NBA_HEALTH_ALERT gates refit failed; previous gates kept"
  "$PY" "$ROOT/tools/run_nba_research.py" --dates "$TODAY" --data-root "$ROOT/data" --history "$HIST"
  "$PY" "$ROOT/tools/nba_learning.py" record --data-root "$ROOT/data" || echo "ODIN_NBA_HEALTH_ALERT ledger record failed"
  "$PY" "$ROOT/tools/nba_learning.py" health --data-root "$ROOT/data" || true
} >>"$LOG" 2>&1
