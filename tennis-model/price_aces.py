"""
TOTAL ACES: price an upcoming match, compare it with a bookie's line, and log it.

Examples (from the tennis-model folder):
    python price_aces.py "Player One" "Player Two" hard --tournament "Brisbane"
    python price_aces.py "Player One" "Player Two" hard --tournament "Brisbane" --line 22.5 --odds 1.87 1.87
    python price_aces.py "Player One" "Player Two" hard --tournament "Australian Open" --best-of 5 \\
           --line 34.5 --odds 1.90 1.83 --bookie Sportsbet --log

--odds is OVER first, then UNDER. Without --line you get a table of fair odds at
the likely lines. --log adds a row to tracking/ace_bets.csv, whether or not it's a
bet: every line you save helps to build the price history we don't have yet.
Afterwards, fill in closing_line, closing_over, closing_under and total_aces.

Run aces_evaluate.py once first: it fits the formula this script uses.
Player names, --tournament, --speed and --no-update work as in price_match.py.

Before betting, check the bookie's retirement rule. Some void ace bets if a player
retires, some let them stand. These chances assume the match is finished.
"""

import argparse
import csv
import datetime as dt
import json
import math
import os

import numpy as np
import pandas as pd

from aces_evaluate import MODEL_FILE
from aces_model import (AVG_HOLD, ELO_PARAMS, MIN_STATS, SETTINGS, ace_features, features_row, middle_line,
                        predict, prob_over, prob_under)
from betting_math import fair_odds, kelly_stake, remove_margin
from court_speed import court_name, index
from elo_model import HERE, load_matches, run_elo
from price_match import (BANKROLL, KELLY_FRACTION, MAX_GAP, MIN_EDGE, PLAYER_STALE_DAYS, b_id, choose_speed,
                         find_player)
from update_results import update_if_old

LOG_FILE = os.path.join(HERE, "tracking", "ace_bets.csv")
LOG_COLUMNS = ["logged_at", "event", "surface", "best_of", "player_a", "player_b", "model_average", "bookie", "line",
               "odds_over", "odds_under", "model_p_over", "bet_on", "stake", "closing_line", "closing_over",
               "closing_under", "total_aces"]
EVENT_DAYS = 16   # an event that started within this many days can still be going


def this_event(df, tournament, surface, profiles):
    """If the event is already under way: (aces so far v expected on the log scale, aces so far, court speed
    going into it). Otherwise (0, 0, None)."""
    recent = df[(df["date"] >= pd.Timestamp.today() - pd.Timedelta(days=EVENT_DAYS)) & (df["surface"] == surface)]
    if tournament:
        recent = recent[recent["tourney_name"].map(court_name) == court_name(tournament)]
    if not tournament or recent.empty:
        return 0.0, 0, None
    last = recent.iloc[-1]
    aces, expected = profiles.events.get((last["tourney_id"], surface), (0.0, 0.0))
    prior = SETTINGS["event_prior"]
    return math.log((aces + prior) / (expected + prior)), int(aces), last["court_speed"]


def predict_aces(model, players, profiles, a, b, surface, best_of, speed, event):
    """(average aces, spread) for one match. Used by main() below and by auto_log.py."""
    prior, sprior = SETTINGS["prior"], SETTINGS["surface_prior"]
    pa, pb = profiles[b_id(players, a)], profiles[b_id(players, b)]
    server, returner = features_row(pa.serve(prior), pb.serve(prior), pa.allow(prior), pb.allow(prior),
                                    pa.on_surface(surface, sprior), pb.on_surface(surface, sprior))
    w = ELO_PARAMS["surface_weight"]
    row = pd.DataFrame([{"surface": surface, "best_of": best_of, "court_speed": speed, "log_server": server,
                         "log_returner": returner, "log_event": event, "hold": pa.hold() + pb.hold() - 2 * AVG_HOLD,
                         "gap": abs(a.blended(surface, w) - b.blended(surface, w)) / 400.0}])
    return tuple(float(v[0]) for v in predict(model, row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player_a")
    ap.add_argument("player_b")
    ap.add_argument("surface", choices=["hard", "clay", "grass"])
    ap.add_argument("--best-of", type=int, choices=[3, 5], default=3, help="5 for men's Grand Slam main draws")
    ap.add_argument("--line", type=float, help="the bookie's total aces line, e.g. 22.5")
    ap.add_argument("--odds", nargs=2, type=float, metavar=("OVER", "UNDER"))
    ap.add_argument("--bookie", default="")
    ap.add_argument("--event", default="")
    ap.add_argument("--tournament", default="", help="city, e.g. 'Brisbane': matters a lot for aces")
    ap.add_argument("--speed", type=float, help="set the court speed yourself (100 = average court)")
    ap.add_argument("--log", action="store_true", help="add this line to tracking/ace_bets.csv")
    ap.add_argument("--no-update", action="store_true", help="don't fetch new results first")
    args = ap.parse_args()
    if args.speed is not None and not 30 <= args.speed <= 250:
        raise SystemExit("--speed should be between 30 and 250 (100 = average court).")
    if (args.odds or args.log) and args.line is None:
        raise SystemExit("Add the bookie's line too, e.g. --line 22.5")
    if args.line is not None and args.line <= 0:
        raise SystemExit("--line should be above 0.")
    if args.odds and min(args.odds) <= 1:
        raise SystemExit("--odds are decimal odds, so both should be above 1 (e.g. 1.87 1.87).")
    if args.log and not args.odds:
        raise SystemExit("--log needs --odds")
    if not os.path.exists(MODEL_FILE):
        raise SystemExit("Run this once first:  python aces_evaluate.py")
    with open(MODEL_FILE) as f:
        model = json.load(f)

    if not args.no_update:
        update_if_old()
    df = load_matches()
    _, players = run_elo(df, ELO_PARAMS)
    surface = args.surface.capitalize()
    (a, err_a), (b, err_b) = find_player(players, args.player_a), find_player(players, args.player_b)
    if err_a or err_b:
        raise SystemExit("\n\n".join(e for e in (err_a, err_b) if e) + "\n\nNothing was priced or logged.")
    if a is b:
        raise SystemExit(f"Both names point to the same player ({a.name}). Nothing was priced or logged.")
    _, profiles = ace_features(df)
    pa, pb = profiles[b_id(players, a)], profiles[b_id(players, b)]
    speed, speed_note = choose_speed(df, args, surface)
    event, event_aces, speed_before = this_event(df, args.tournament, surface, profiles)
    if speed_before is not None and args.speed is None:
        speed = speed_before   # this event's own aces are counted separately, so don't count them twice

    prior, sprior = SETTINGS["prior"], SETTINGS["surface_prior"]
    mu, r = predict_aces(model, players, profiles, a, b, surface, args.best_of, speed, event)

    print(f"\n{a.name}  vs  {b.name}  on {surface}, best of {args.best_of}")
    for pl, p in ((a, pa), (b, pb)):
        print(f"  {pl.name:28s} serve {100 * p.serve(prior) * p.on_surface(surface, sprior):4.0f}   "
              f"aces allowed {100 * p.allow(prior):4.0f}   ({p.n} matches with ace stats, last played "
              f"{pl.last_date:%Y-%m-%d})")
    print("  (100 = average player, court and opponent already allowed for. Lower 'aces allowed' = better returner.)")
    print(f"  Court speed {index(speed):.0f}: {speed_note}")
    if event_aces:
        print(f"  This event so far: {event_aces} aces, {math.exp(event) - 1:+.0%} on what was expected.")
    mid = float(middle_line(mu, r))
    print(f"\nModel: {mu:.1f} aces on average. 50/50 line is about {mid:g}.")
    lines = [x for x in np.arange(mid - 4, mid + 5, 2) if x > 0]
    if args.line is not None and args.line not in lines:
        lines = sorted(lines + [args.line])
    print("   line    over  (fair odds)   under  (fair odds)")
    for x in lines:
        # On a whole-number line the stake comes back if it lands exactly, so leave that out of the chances.
        o, u = float(prob_over(mu, r, x)), float(prob_under(mu, r, x))
        o, u = o / (o + u), u / (o + u)
        print(f"  {x:5g}  {o:6.1%}  ({fair_odds(o):5.2f})     {u:6.1%}  ({fair_odds(u):5.2f})"
              + ("   <- bookie's line" if x == args.line else ""))

    no_bet = [f"{pl.name} has only {p.n} matches with ace stats (need {MIN_STATS})"
              for pl, p in ((a, pa), (b, pb)) if p.n < MIN_STATS]
    for reason in no_bet:
        print(f"  NO BET: {reason}.")
    for pl in (a, b):
        days = (pd.Timestamp.today() - pl.last_date).days
        if days > PLAYER_STALE_DAYS:
            print(f"  WARNING: {pl.name}'s newest result in the data is {days} days old. Treat this with caution.")
    if not args.tournament and args.speed is None:
        print("  WARNING: no --tournament given. Court speed matters a lot for aces, so add it if you can.")

    bet_on, stake = "", 0.0
    if args.odds:
        over, under = float(prob_over(mu, r, args.line)), float(prob_under(mu, r, args.line))
        p_over = over / (over + under)
        fair_over, fair_under, margin = remove_margin(*args.odds)
        gap = abs(p_over - fair_over)
        print(f"\nBookie {args.line:g}: over {args.odds[0]:.2f} / under {args.odds[1]:.2f}. Margin {margin:.1%}, "
              f"bookie's fair view over {fair_over:.1%}, under {fair_under:.1%}")
        for name, win, lose, price in (("over", over, under, args.odds[0]), ("under", under, over, args.odds[1])):
            ev = win * (price - 1) - lose
            ok = ev > MIN_EDGE and gap <= MAX_GAP and not no_bet
            k = kelly_stake(win / (win + lose), price, BANKROLL, KELLY_FRACTION) if ok else 0.0
            print(f"  {name:6s} EV per $1 {ev:+.3f}   suggested PAPER stake ${k:.2f} (of ${BANKROLL:,.0f})")
            if k > stake:
                bet_on, stake = name, round(k, 2)
        if gap > MAX_GAP:
            print(f"  NO BET: model and bookie differ by {gap:.0%}. Gaps this big usually mean the bookie knows "
                  "something, or the line, surface or best-of is typed wrong.")
        print("  Paper only for now: this model has never been tested against real ace prices.")

    if args.log:
        new = not os.path.exists(LOG_FILE)
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                wr.writeheader()
            wr.writerow({"logged_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                         "event": args.event or args.tournament, "surface": surface, "best_of": args.best_of,
                         "player_a": a.name, "player_b": b.name, "model_average": round(mu, 2),
                         "bookie": args.bookie, "line": args.line, "odds_over": args.odds[0],
                         "odds_under": args.odds[1], "model_p_over": round(p_over, 4), "bet_on": bet_on,
                         "stake": stake, "closing_line": "", "closing_over": "", "closing_under": "",
                         "total_aces": ""})
        print(f"\nLogged to {LOG_FILE}. Later, fill in the closing line and odds, and total_aces.")


if __name__ == "__main__":
    main()
