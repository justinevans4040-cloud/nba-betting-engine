# ODIN LineForge NBA

Prices an NBA game against the betting lines: spread, total, moneyline, and one player prop. For each market it gives a win chance, expected value for both sides, and a pick (or PASS) with a capped bet size.

Needs only Python 3.10+ and NumPy.

## Run it

```bash
pip install -r requirements.txt
python3 -m odin_nba                                  # sample game: Warriors @ Celtics
python3 -m odin_nba --game my_game.json --bankroll 5000
python3 -m odin_nba --history past_games.csv         # calibrate + train on real past games
python3 -m odin_nba --json                           # raw output for the app
```

Run the tests:

```bash
python3 -m unittest discover -s tests -t .
```

## Put it on Ichabod (from the Lenovo)

Copy the `deploy` folder to the Lenovo, then in PowerShell:

```powershell
cd <path>\deploy
.\Push-OdinNba.ps1                                   # install or update on Ichabod
.\Run-OdinNba.ps1                                    # price the sample game
.\Run-OdinNba.ps1 -GameFile .\tonight.json -Bankroll 5000
```

`Push-OdinNba.ps1` stages the installer in `C:\Users\justi\AppData\Local\Temp\odin-living\`, copies it to Ichabod `/tmp/`, and runs it over ssh. On Ichabod the installer:

- builds the new version next to the live one and runs all tests first; if anything fails, the live app is not touched
- installs to `~/.local/share/odin-lineforge-nba/` (`app`, `data`, `venv`) with settings in `~/.config/odin-lineforge-nba/odin.env`, keeping the last 3 versions as `app.bak-*`
- adds `~/.local/bin/odin-nba`, which uses `data/past_games.csv` automatically once that file exists

It does not touch the NFL engine, timers, Funnel, or any port.

After changing engine code, rebuild the installer with `python3 tools/build_installer.py` (a test fails if you forget).

## How a pick is made

1. **Ratings projection.** Score from offense/defense ratings and pace, plus home court (2.8 pts), altitude for Denver/Utah (1.2 pts), back-to-back, rest, and travel miles.
2. **Injuries and news.** Points removed for players on the report, scaled by status. News headlines add a small nudge, capped at 1 point. Rest words like "b2b" or "rested" are ignored there because rest days are already counted.
3. **Win chance.** The projected margin becomes a cover chance using how far real results land from the line (12.5 pts by default, or measured from your past-games file).
4. **Neural network (optional).** Trained only from a real past-games CSV. It grades itself on the most recent games it never saw and turns on only if it beats a no-edge baseline. Otherwise it stays off and the report says so.
5. **Market blend.** The final chance is 50% model, 50% the line's no-vig price. Closing lines are sharp, so this stops a model mistake from becoming a fake huge edge.
6. **Pick.** Expected value is computed for both sides. Bet the better side only if EV is at least 2%, otherwise PASS. Stake is quarter-Kelly, capped at 3% of bankroll. Any edge over 8% gets a "double-check" warning.

Pushes are handled on whole-number lines. Player props use a negative binomial distribution, because real stat lines vary more than Poisson allows. Two-leg parlays use a true Gaussian copula (`odin_nba.distributions.parlay_probability`).

## Game file

See `samples/celtics_vs_warriors.json`. Spread is the home line: `-6.5` means home is favored by 6.5. Optional keys: `home_travel_miles`, `away_travel_miles`, `vegas_total` with `total_over_odds`/`total_under_odds`, `moneyline_home`/`moneyline_away`, and `sample_player_prop` with `over_odds`/`under_odds`.

Only list injuries the team's season ratings don't already reflect. A player out since October is already in the numbers.

## Past-games CSV

One row per game, home-team point of view, columns:

```
date,home_net,away_net,home_rest,away_rest,injury_net,news_net,closing_spread,home_margin
```

- `closing_spread`: closing home line (-6.5 = home favored by 6.5)
- `home_margin`: final home score minus away score
- `injury_net`: home injury points minus away injury points (same scale as the engine)

Use pre-game values for every column (ratings as of that morning, not end of season), or the network will learn from the future and look better than it is.

## Default numbers to tune

All in `EngineConfig` / `RatingConfig`: spread spread-of-outcomes 12.5, total 18.0, market weight 0.5, minimum EV 2%, quarter-Kelly, 3% max stake, prop variance ratios (points 1.8, rebounds 1.4, assists 1.5, threes 1.3). These are reasonable starting points, not fitted to real data yet.
