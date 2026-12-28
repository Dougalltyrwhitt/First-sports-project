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

Hard no-bet rules (the price is still shown, but no stake is suggested):
  * either player is over MAX_AGE (33) on the day you run this, or
  * either player has fewer than MIN_MATCHES_TO_BET rated matches.
  * the model says bet on a player who is H2H_ALERT (3) or more meetings
    behind in their head to head with this opponent (0-3, 1-4, 0-5...).

COURT SPEED: add --tournament so the price allows for how fast that court is:
    python price_match.py "Player One" "Player Two" hard --tournament "Canberra" --odds 1.85 1.95
Use the city as it appears in the data ("Canberra", not "Canberra International").
The speed comes from past aces there (see court_speed.py). If the tournament isn't
in the data on that surface, the script says so, suggests close names, and uses a
typical court for the surface. If you know better than the data (new courts, moved
indoors), set it yourself: --speed 120 (100 = average court, 130 = very fast hard,
75 = typical clay). This only matters once evaluate.py has switched court speed on.

If a player played a 3-hour+ match yesterday, add --tired-a or --tired-b
(the data has no match-day dates, so you have to tell the script yourself).
This only changes the price if evaluate.py found the fatigue rule worth keeping.

With --odds it shows the bookie margin, the market's fair probabilities,
your model's probabilities, expected value and a 1/4 Kelly stake.
Before pricing it fetches the latest ATP tour and Challenger results
(update_results.py) if the last update is more than 12 hours old, so ratings
are current without you doing anything. --no-update skips that.

With --log it adds a row to tracking/paper_bets.csv (see tracker.py).
"""

import argparse
import csv
import datetime as dt
import difflib
import math
import os
import re
import unicodedata

from court_speed import court_speeds, find_court, index
from betting_math import expected_value, fair_odds, kelly_stake, remove_margin
from update_results import update_if_old
from elo_model import DEFAULT_PARAMS, HERE, load_matches, load_params, rule_adjustment, run_elo, win_probability

LOG_FILE = os.path.join(HERE, "tracking", "paper_bets.csv")
LOG_COLUMNS = ["logged_at", "event", "surface", "player_a", "player_b", "model_p_a", "bookie",
               "odds_a", "odds_b", "bet_on", "stake", "closing_odds_a", "closing_odds_b", "winner"]
PLAYER_STALE_DAYS = 45   # warn when a player's newest result is this much older than the data's newest
MIN_MATCHES_TO_BET = 30  # fewer than this: rating rests on too few results (see README)
MAX_AGE = 33             # hard rule: never bet on a player older than this
H2H_ALERT = 3            # no bet on a player behind by this many in the head to head
TIRED_PENALTY = 20       # rating points off for --tired-a/--tired-b if evaluate.py didn't set one.
                         # In the data, players coming off a 3h+ match the round before won about
                         # 3 points less often than Elo expected (43% vs 46%), which is about 20 points.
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


def choose_speed(df, args, surface, known=None):
    """(log court speed, where it came from) for the match being priced.
    known: court_speeds(df), if it has already been worked out."""
    if args.speed is not None:
        return math.log(args.speed / 100), "the speed you set."
    _, courts, surfaces = known or court_speeds(df)
    typical = surfaces[surface]
    if not args.tournament:
        return typical, f"a typical {surface.lower()} court. Add --tournament to use the real one."
    key, close = find_court(courts, args.tournament, surface)
    if key is None:
        hint = f" Close names: {', '.join(c.title() for c in close)}." if close else ""
        return typical, (f"'{args.tournament}' isn't in the data on {surface.lower()}, so this is a typical "
                         f"{surface.lower()} court.{hint}")
    speed, expected, matches = courts[key]
    thin = " Not much history, so it's pulled toward the surface average." if expected < 100 else ""
    return speed, (f"{key[0].title()}, from {matches} past matches with stats "
                   f"(typical {surface.lower()} court: {index(typical):.0f}).{thin}")


def b_id(players, target):
    """The player id of a Player object (head to head is stored by opponent id)."""
    return next(pid for pid, pl in players.items() if pl is target)


def chance_a_wins(players, params, a, b, surface, speed, today, tired_a=False, tired_b=False):
    """(chance A wins, rating points the extra rules add to A). Used by main() below and by auto_log.py."""
    w = params["surface_weight"]
    age_a, age_b = a.age_on(today), b.age_on(today)
    h2h_sum, h2h_n, _ = a.h2h.get(b_id(players, b), [0.0, 0, 0])
    ace_a, ret_a = a.serve_profile()
    ace_b, ret_b = b.serve_profile()
    nan = float("nan")
    adj = float(rule_adjustment(params, a.form_score(), b.form_score(), h2h_sum, h2h_n,
                                float(tired_a), float(tired_b),
                                nan if age_a is None else age_a, nan if age_b is None else age_b,
                                a.hand, b.hand, ace_a, ret_a, ace_b, ret_b, surface,
                                speed, a.speed_pref(speed), b.speed_pref(speed)))
    return win_probability(a.blended(surface, w) + adj, b.blended(surface, w)), adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player_a")
    ap.add_argument("player_b")
    ap.add_argument("surface", choices=["hard", "clay", "grass"])
    ap.add_argument("--odds", nargs=2, type=float, metavar=("ODDS_A", "ODDS_B"))
    ap.add_argument("--bookie", default="")
    ap.add_argument("--event", default="", help="e.g. 'Challenger Canberra R16'")
    ap.add_argument("--tournament", default="", help="city, e.g. 'Canberra': prices in how fast that court is")
    ap.add_argument("--speed", type=float, help="set the court speed yourself (100 = average court)")
    ap.add_argument("--log", action="store_true", help="add this match to tracking/paper_bets.csv")
    ap.add_argument("--tired-a", action="store_true", help="player A played a 3h+ match yesterday")
    ap.add_argument("--tired-b", action="store_true", help="player B played a 3h+ match yesterday")
    ap.add_argument("--no-update", action="store_true",
                    help="don't fetch new results first (by default it does, if the last update is 12h+ old)")
    args = ap.parse_args()
    if args.speed is not None and not 30 <= args.speed <= 250:
        raise SystemExit("--speed should be between 30 and 250 (100 = average court, 130 = very fast hard court).")

    if not args.no_update:
        update_if_old()
    params = {**DEFAULT_PARAMS, **(load_params() or {})}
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
    today = dt.date.today()
    age_a, age_b = a.age_on(today), b.age_on(today)
    _, h2h_n, h2h_wins = a.h2h.get(b_id(players, b), [0.0, 0, 0])
    ace_a, _ = a.serve_profile()
    ace_b, _ = b.serve_profile()
    speed, speed_note = choose_speed(df, args, surface)
    pref_a, pref_b = a.speed_pref(speed), b.speed_pref(speed)
    if (args.tired_a or args.tired_b) and not params.get("fatigue_penalty"):
        # The fatigue effect is real but too rare to move evaluate.py's overall score, so it
        # usually isn't switched on there. When YOU know a player is tired, use the measured size.
        params["fatigue_penalty"] = TIRED_PENALTY
    nan = float("nan")
    p_a, adj = chance_a_wins(players, params, a, b, surface, speed, today, args.tired_a, args.tired_b)
    # How much of that came from serve and court speed (for the explanation line below).
    court_rules = {k: params.get(k, 0.0) for k in ("grass_serve_weight", "ace_speed_weight", "speed_pref_weight")}
    court_adj = float(rule_adjustment(court_rules, 0.0, 0.0, 0.0, 0, 0.0, 0.0, nan, nan, ace_a=ace_a, ace_b=ace_b,
                                      surface=surface, court_speed=speed, pref_a=pref_a, pref_b=pref_b))

    print(f"\n{a.name}  vs  {b.name}  on {surface}")
    for pl, r, age in ((a, ra, age_a), (b, rb, age_b)):
        age_txt = f"{age:4.1f}" if age is not None else "  ? "
        print(f"  {pl.name:28s} rating {r:6.0f}   rated matches {pl.matches:4d}   age {age_txt}   "
              f"form {pl.form_score():+.2f}   last played {pl.last_date:%Y-%m-%d}")
    print(f"  Head to head: {a.name} {h2h_wins}-{h2h_n - h2h_wins} {b.name} (completed matches in the data).  "
          f"Hands: {a.hand} v {b.hand}.")
    print(f"  Extra rules move {a.name} by {adj:+.0f} rating points.")
    print(f"  Court speed {index(speed):.0f} (100 = average court): {speed_note}")
    if court_rules["ace_speed_weight"] or court_rules["speed_pref_weight"] or surface == "Grass":
        fmt = lambda x: "no stats" if x != x else f"{x:.1%}"
        print(f"    Ace rates {fmt(ace_a)} v {fmt(ace_b)} (last 30 matches with stats). Serve and court speed are "
              f"worth {court_adj:+.0f} of those points to {a.name}.")
    if not (court_rules["ace_speed_weight"] or court_rules["speed_pref_weight"]):
        print("    Court speed is NOT changing this price: it's switched off. Run evaluate.py once to test it "
              "and switch it on.")
    print(f"\nModel: {a.name} {p_a:.1%} (fair odds {fair_odds(p_a):.2f})   "
          f"{b.name} {1 - p_a:.1%} (fair odds {fair_odds(1 - p_a):.2f})")

    # Hard no-bet rules
    no_bet = []
    for pl, age in ((a, age_a), (b, age_b)):
        if age is None:
            no_bet.append(f"{pl.name}'s age is unknown, so the over-{MAX_AGE} rule can't be checked")
        elif age > MAX_AGE:
            no_bet.append(f"{pl.name} is {age:.1f}, over the {MAX_AGE} age limit")
        if pl.matches < MIN_MATCHES_TO_BET:
            no_bet.append(f"{pl.name} has only {pl.matches} rated matches (need {MIN_MATCHES_TO_BET})")
    for reason in no_bet:
        print(f"  NO BET: {reason}.")
    days_stale = (dt.datetime.now() - data_end.to_pydatetime()).days
    if days_stale > 14:
        print(f"  WARNING: results data ends {data_end:%Y-%m-%d} ({days_stale} days ago). Recent form, "
              "injuries and new players are missing. Run update_results.py first.")
    for pl in (a, b):
        gap_days = (data_end - pl.last_date).days
        if gap_days > PLAYER_STALE_DAYS:
            print(f"  WARNING: {pl.name}'s newest result in the data is {pl.last_date:%Y-%m-%d}, {gap_days} days "
                  "before the newest results. If he has played since (often ITF M15/M25, which the free "
                  "update doesn't cover), his rating is out of date. Treat this price with caution.")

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
            k = kelly_stake(p, price, BANKROLL, KELLY_FRACTION) if (ev > MIN_EDGE and trust and not no_bet) else 0.0
            print(f"  {name:28s} EV per $1 {ev:+.3f}   suggested stake ${k:.2f} (of ${BANKROLL:,.0f})")
            if k > stake:
                bet_on, stake = ("A" if name == a.name else "B"), round(k, 2)
        h2h_behind = {"A": (h2h_n - h2h_wins) - h2h_wins, "B": h2h_wins - (h2h_n - h2h_wins)}
        if bet_on and h2h_behind[bet_on] >= H2H_ALERT:
            who = a.name if bet_on == "A" else b.name
            print(f"  NO BET (head-to-head alert): {who} is {h2h_behind[bet_on]} behind in the head to head "
                  f"with this opponent. Stake set to $0.")
            bet_on, stake = "", 0.0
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
