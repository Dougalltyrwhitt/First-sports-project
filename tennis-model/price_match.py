"""
STEP 5: Price a real upcoming match and (optionally) log it for paper trading.

Examples (from the tennis-model folder):
    python price_match.py "Player One" "Player Two" clay
    python price_match.py "Player One" "Player Two" hard --odds 1.85 1.95
    python price_match.py "Player One" "Player Two" hard --odds 1.85 1.95 --bookie Sportsbet --log

Names don't need to be exact: the script finds the closest match and shows
you who it picked, so CHECK the names it prints.

With --odds it shows the bookie margin, the market's fair probabilities,
your model's probabilities, expected value and a 1/4 Kelly stake.
With --log it adds a row to tracking/paper_bets.csv (see tracker.py).
"""

import argparse
import csv
import datetime as dt
import difflib
import os

from betting_math import expected_value, fair_odds, kelly_stake, remove_margin
from elo_model import DEFAULT_PARAMS, HERE, load_matches, load_params, run_elo, win_probability

LOG_FILE = os.path.join(HERE, "tracking", "paper_bets.csv")
LOG_COLUMNS = ["logged_at", "event", "surface", "player_a", "player_b", "model_p_a", "bookie",
               "odds_a", "odds_b", "bet_on", "stake", "closing_odds_a", "closing_odds_b", "winner"]
MIN_MATCHES = 20
BANKROLL = 1000.0     # pretend bankroll for stake suggestions; change to yours
KELLY_FRACTION = 0.25  # 1/4 Kelly
MIN_EDGE = 0.03       # don't suggest bets below +3% EV: small edges are usually model error
MAX_GAP = 0.10        # don't suggest bets when model and market disagree by more than 10 points:
                      # at that size the model is far more likely to be missing information


def find_player(players, name):
    names = {pl.name: pid for pid, pl in players.items()}
    close = difflib.get_close_matches(name, names.keys(), n=1, cutoff=0.6)
    if not close:
        raise SystemExit(f"Couldn't find a player called '{name}'. Check spelling (use full name).")
    return players[names[close[0]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player_a")
    ap.add_argument("player_b")
    ap.add_argument("surface", choices=["hard", "clay", "grass"])
    ap.add_argument("--odds", nargs=2, type=float, metavar=("ODDS_A", "ODDS_B"))
    ap.add_argument("--bookie", default="")
    ap.add_argument("--event", default="", help="e.g. 'Challenger Canberra R16'")
    ap.add_argument("--log", action="store_true", help="add this match to tracking/paper_bets.csv")
    args = ap.parse_args()

    params = load_params() or DEFAULT_PARAMS
    df = load_matches()
    _, players = run_elo(df, params)
    data_end = df["date"].max()

    surface = args.surface.capitalize()
    a, b = find_player(players, args.player_a), find_player(players, args.player_b)
    w = params["surface_weight"]
    ra, rb = a.blended(surface, w), b.blended(surface, w)
    p_a = win_probability(ra, rb)

    print(f"\n{a.name}  vs  {b.name}  on {surface}")
    for pl, r in ((a, ra), (b, rb)):
        print(f"  {pl.name:28s} rating {r:6.0f}   rated matches {pl.matches:4d}   "
              f"last played {pl.last_date:%Y-%m-%d}")
    print(f"\nModel: {a.name} {p_a:.1%} (fair odds {fair_odds(p_a):.2f})   "
          f"{b.name} {1 - p_a:.1%} (fair odds {fair_odds(1 - p_a):.2f})")

    # Honest warnings
    if min(a.matches, b.matches) < MIN_MATCHES:
        print("  WARNING: a player has fewer than 20 rated matches. Treat this price as a rough guess.")
    days_stale = (dt.datetime.now() - data_end.to_pydatetime()).days
    if days_stale > 14:
        print(f"  WARNING: results data ends {data_end:%Y-%m-%d} ({days_stale} days ago). Recent form, "
              "injuries and new players are missing. See README 'Keeping data current'.")

    bet_on, stake = "", 0.0
    if args.odds:
        oa, ob = args.odds
        fa, fb, margin = remove_margin(oa, ob)
        print(f"\nBookie {oa:.2f} / {ob:.2f}: margin {margin:.1%}, market's fair view "
              f"{a.name} {fa:.1%}, {b.name} {fb:.1%}")
        gap = abs(p_a - fa)
        trust = gap <= MAX_GAP
        for name, p, price in ((a.name, p_a, oa), (b.name, 1 - p_a, ob)):
            ev = expected_value(p, price)
            k = kelly_stake(p, price, BANKROLL, KELLY_FRACTION) if (ev > MIN_EDGE and trust) else 0.0
            print(f"  {name:28s} EV per $1 {ev:+.3f}   suggested stake ${k:.2f} (of ${BANKROLL:,.0f})")
            if k > stake:
                bet_on, stake = ("A" if name == a.name else "B"), round(k, 2)
        if not trust:
            print(f"  NO BET: model and market differ by {gap:.0%}. Gaps this big usually mean the market "
                  "knows something (injury, motivation, data gap), not that you found a gift.")

    if args.log:
        if not args.odds:
            raise SystemExit("--log needs --odds")
        new = not os.path.exists(LOG_FILE)
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                wr.writeheader()
            wr.writerow({"logged_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "event": args.event,
                         "surface": surface, "player_a": a.name, "player_b": b.name,
                         "model_p_a": round(p_a, 4), "bookie": args.bookie, "odds_a": args.odds[0],
                         "odds_b": args.odds[1], "bet_on": bet_on, "stake": stake,
                         "closing_odds_a": "", "closing_odds_b": "", "winner": ""})
        print(f"\nLogged to {LOG_FILE}. Later, fill in closing_odds_a/b and winner (A, B or void).")


if __name__ == "__main__":
    main()
