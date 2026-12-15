"""
STEP 5: Price a real upcoming match and (optionally) log it for paper trading.

Examples (from the tennis-model folder):
    python price_match.py "Player One" "Player Two" clay
    python price_match.py "Player One" "Player Two" hard --odds 1.85 1.95
    python price_match.py "Player One" "Player Two" hard --odds 1.85 1.95 --bookie Sportsbet --log

Names must match a player in the data (capitals and accents don't matter, so
"stan wawrinka" finds "Stan Wawrinka"). If a name isn't found, or more than one
player has that name, the script stops, logs nothing, and suggests close
spellings for you to copy. It never guesses.

With --odds it shows the bookie margin, the market's fair probabilities,
your model's probabilities, expected value and a 1/4 Kelly stake.
With --log it adds a row to tracking/paper_bets.csv (see tracker.py).
"""

import argparse
import csv
import datetime as dt
import difflib
import os
import re
import unicodedata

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


def normalise(name):
    """'  JOSÉ  pérez-Ruiz ' -> 'jose perez ruiz': ignore capitals, accents, hyphens and extra spaces."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return " ".join(re.sub(r"[-.'’]", " ", name).lower().split())


def describe(pl):
    return f"{pl.name}  (last played {pl.last_date:%Y-%m-%d}, {pl.matches} rated matches)"


def find_player(players, name):
    """Return (player, None) for an exact match, or (None, error message) otherwise.

    We deliberately do NOT guess: a wrong player gives a confident, wrong price.
    """
    target = normalise(name)
    exact = [pl for pl in players.values() if normalise(pl.name) == target]
    if len(exact) == 1:
        return exact[0], None

    if len(exact) > 1:
        lines = [f"More than one player is called '{name}':"]
        lines += [f"    {describe(pl)}" for pl in sorted(exact, key=lambda p: p.last_date, reverse=True)]
        lines.append("  Either these are different people, or the data has split one player's record in two\n"
                     "  (common in lower-tier results). Either way the rating can't be trusted, so skip\n"
                     "  this match rather than guess.")
        return None, "\n".join(lines)

    # Not found: suggest players who share a word with the name (e.g. same surname),
    # plus close spellings, most recently active first.
    by_norm = {}
    for pl in players.values():
        by_norm.setdefault(normalise(pl.name), []).append(pl)
    words = set(target.split())
    similar = set(difflib.get_close_matches(target, by_norm.keys(), n=5, cutoff=0.75))
    similar |= {n for n in by_norm if words <= set(n.split())}  # e.g. just the surname
    if not similar:  # fall back to anyone sharing their surname (last word)
        similar = {n for n in by_norm if target and n.split()[-1] == target.split()[-1]}
    suggestions = sorted((pl for n in similar for pl in by_norm[n]), key=lambda p: p.last_date, reverse=True)[:8]

    lines = [f"Player not found: '{name}'."]
    if suggestions:
        lines.append("  Did you mean one of these? (copy the name exactly)")
        lines += [f"    {describe(pl)}" for pl in suggestions]
    else:
        lines.append("  No similar names either. Check the spelling and use their full name, "
                     "or they may be missing from the data (see README 'Keeping data current').")
    return None, "\n".join(lines)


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
    (a, err_a), (b, err_b) = find_player(players, args.player_a), find_player(players, args.player_b)
    errors = [e for e in (err_a, err_b) if e]
    if errors:
        raise SystemExit("\n\n".join(errors) + "\n\nNothing was priced or logged.")
    if a is b:
        raise SystemExit(f"Both names point to the same player ({a.name}). Nothing was priced or logged.")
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
