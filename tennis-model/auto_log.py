"""
STEP 7: Log odds, closing odds and results by itself (paper trading, all three models).

Set up once:
    python auto_log.py --setup     # paste your free PropLine key (it stays on your Mac)
    python auto_log.py --check     # shows which bookies and matches the key can see

Then leave this running in a Terminal window:
    python auto_log.py

It prints each new PAPER bet as it finds it, with a Mac pop-up. In a second window:
    python auto_log.py --bets        # paper bets on matches that haven't started
    python auto_log.py --report      # how the models are doing
    python auto_log.py --test-alert  # check the pop-up works

What it does every 10 minutes
-----------------------------
1. Asks PropLine (prop-line.com) for ATP, Challenger and men's United Cup singles odds:
   match winner, total aces and total games.
2. When a match is about 24 hours away, prices it with your models and adds a row to
   tracking/auto_matches.csv, plus one row per bookie with an aces line to
   tracking/auto_aces.csv. EVERY match is logged, and bet_on says whether your rules
   would have bet. That row's price never changes afterwards.
3. Keeps overwriting the row's close_ columns until the match starts, so what's left is
   the closing price. close_mins_before says how close to the start it was caught.
   Total games is logged up to three times per bookie, at about 24, 6 and 2 hours out, in
   tracking/auto_games.csv, so the report can compare CLV by when you bet. Pinnacle's line
   is logged too, only to judge the model: you can't bet there from Australia.
4. Every 6 hours, fetches new results (update_results.py) and fills in winners, aces and games.

Matches it can't identify for certain are never guessed. They're listed in
tracking/auto_skipped.csv, and you can fix a name by adding a line to
tracking/auto_names.csv (columns: feed_name,data_name). It works for players and
tournaments. For a brand new tournament, put hard, clay or grass as the data_name.

Limits worth knowing
--------------------
* It only sees prices while your Mac is awake. While it runs it stops the Mac dozing off,
  but closing the lid still puts it to sleep. After waking it carries on, and the report
  leaves out closing prices that were caught too early.
* Sportsbet and PointsBet aren't in the feed. Match winner prices come from the Australian
  bookies that are (AU_BOOKS below).
* Your key is saved in a file in your home folder, never in this one. Don't share it.
* tracking/snapshots/ keeps every price seen. That's PropLine's data: keep it private.
"""

import argparse
import csv
import datetime as dt
import getpass
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

import games_model
from aces_evaluate import MODEL_FILE
from aces_model import ELO_PARAMS, MIN_STATS, ace_features, prob_over, prob_under
from betting_math import expected_value, remove_margin
from court_speed import court_name, court_speeds
from elo_model import DEFAULT_PARAMS, HERE, load_matches, load_params, run_elo
from games_evaluate import MODEL_FILE as GAMES_FILE
from price_aces import predict_aces, this_event
from price_match import (H2H_ALERT, MAX_AGE, MAX_GAP, MIN_EDGE, MIN_MATCHES_TO_BET, b_id, chance_a_wins,
                         choose_speed, find_player, normalise)
from update_results import OUT_FILE, update_if_old

API = "https://api.prop-line.com/v1/sports/tennis/odds"
KEY_FILE = os.path.join(os.path.expanduser("~"), ".propline_key")
TRACKING = os.path.join(HERE, "tracking")
MATCH_LOG = os.path.join(TRACKING, "auto_matches.csv")
ACES_LOG = os.path.join(TRACKING, "auto_aces.csv")
GAMES_LOG = os.path.join(TRACKING, "auto_games.csv")
SKIPPED = os.path.join(TRACKING, "auto_skipped.csv")
NAMES = os.path.join(TRACKING, "auto_names.csv")
SNAPSHOTS = os.path.join(TRACKING, "snapshots")

AU_BOOKS = ["betr_au", "palmerbet", "tab_au", "ladbrokes_au", "playup"]   # bookies you could bet with
SHARP = ["betfair_ex", "pinnacle"]        # what we compare with
TOURS = {"ATP", "Challenger"}             # plus the United Cup, which the feed files under "Team"
EVERY_MINUTES = 10                        # 3 requests each time = 432 a day; the free plan allows 1,000
RESULTS_EVERY_HOURS = 6
GAMES_BOOKS = AU_BOOKS + ["pinnacle"]
GAMES_TIMES = {"24h": (26, 18), "6h": (7, 4), "2h": (2.5, 1)}   # log a total games price in each of these windows
LOG_WITHIN_HOURS = 26                     # price a match once it's this close ("about 24 hours out")
STOP_WAITING_HOURS = 3                    # until then, wait for both an Australian and a Betfair price
CLOSE_WITHIN_MINUTES = 90                 # a "closing" price caught earlier than this doesn't count as one
STALE_MINUTES = 60                        # ignore a price the bookie hasn't shown for this long
GIVE_UP_DAYS = 12                         # no result by then: mark it "missing" (a walkover, or not in the data)
MATCH_MIN_EV = 0.10                       # your match winner rule
NO_BET_LEVELS = {"Grand Slam", "Masters"}
OTHER_NAMES = {"french open": "roland garros", "toronto": "canada", "montreal": "canada", "queens club": "queen s club"}

MATCH_COLUMNS = ["event_id", "start_utc", "logged_utc", "hours_before", "tournament", "court", "level", "surface",
                 "player_a", "player_b", "id_a", "id_b", "met_lately", "model_p_a", "bookie_a", "odds_a", "bookie_b", "odds_b",
                 "betfair_a", "betfair_b", "bet_on", "no_bet_reason", "close_mins_before", "close_betfair_a",
                 "close_betfair_b", "close_pinnacle_a", "close_pinnacle_b", "result"]
ACES_COLUMNS = ["event_id", "start_utc", "logged_utc", "hours_before", "tournament", "court", "level", "surface",
                "best_of", "player_a", "player_b", "id_a", "id_b", "met_lately", "model_average", "model_spread",
                "bookie", "line", "odds_over", "odds_under", "model_p_over", "bet_on", "no_bet_reason",
                "close_mins_before", "close_line", "close_over", "close_under", "total_aces"]
GAMES_COLUMNS = ["event_id", "bet_time", "start_utc", "logged_utc", "hours_before", "tournament", "court", "level",
                 "surface", "best_of", "player_a", "player_b", "id_a", "id_b", "met_lately", "model_average", "bookie",
                 "line", "odds_over", "odds_under", "model_p_over", "bet_on", "no_bet_reason", "close_mins_before",
                 "close_line", "close_over", "close_under", "total_games", "model_chances"]


# ---------------------------------------------------------------- small helpers

def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def parse_time(text):
    """ISO time -> aware UTC time, or None. A time with no zone is taken as UTC."""
    try:
        t = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)


def stamp(t):
    return t.strftime("%Y-%m-%d %H:%M")


def decimal_odds(outcome):
    """PropLine sends American odds: +150 -> 2.50, -200 -> 1.50."""
    if outcome.get("price_decimal"):
        return float(outcome["price_decimal"])
    p = outcome.get("price")
    if not p:
        return None
    return round(1 + (p / 100 if p > 0 else 100 / -p), 3)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, columns, rows):
    """Write to a spare file first, so a crash can't leave a half-written log."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- the odds feed

def read_key():
    key = os.environ.get("PROPLINE_API_KEY", "")
    if not key and os.path.exists(KEY_FILE):
        with open(KEY_FILE) as f:
            key = f.read()
    if not key.strip():
        raise SystemExit("No key saved yet. Run this first:  python auto_log.py --setup")
    return key.strip()


def fetch(key, market, books=None):
    params = {"markets": market}
    if books:
        params["bookmakers"] = ",".join(books)
    r = requests.get(API, params=params, headers={"X-API-Key": key}, timeout=60)
    if r.status_code in (401, 403):
        raise SystemExit(f"PropLine refused the key (HTTP {r.status_code}). Run:  python auto_log.py --setup")
    if not r.ok:
        raise RuntimeError(f"PropLine answered HTTP {r.status_code} for {market}: {r.text[:200]}")
    return r.json()


UNNAMED = "no tournament named yet"


def is_united_cup(name):
    return "united cup" in normalise(name)


def why_not(event):
    """Why a match isn't logged, or "" if it is: we want ATP, Challenger and United Cup singles that haven't
    started. United Cup women get this far too: Models.price() drops them, because the feed doesn't say who's who."""
    tour, start = event.get("tour"), parse_time(event.get("commence_time"))
    if tour and tour not in TOURS and not (tour == "Team" and is_united_cup(event.get("tournament"))):
        return "not ATP, Challenger or United Cup"
    if event.get("is_outright") or not event.get("home_team") or not event.get("away_team"):
        return "tournament winner odds, not a match"
    if event.get("doubles") or "/" in event["home_team"]:
        return "doubles"
    if start is None:
        return "no start time"
    if event.get("live") or start <= now_utc():
        return "already started"
    return "" if tour else UNNAMED


def wanted(event):
    return not why_not(event)


def markets_of(event, key):
    """(bookie, market, current outcomes) for one market type. Full match only, nothing gone stale."""
    for book in event.get("bookmakers") or []:
        for m in book.get("markets") or []:
            if m.get("key") != key or m.get("team") or re.match(r"(s|set)\W?\d", str(m.get("period") or "").lower()):
                continue
            fresh = []
            for o in m.get("outcomes") or []:
                seen = parse_time(o.get("last_seen_at"))
                if decimal_odds(o) and (seen is None or now_utc() - seen < dt.timedelta(minutes=STALE_MINUTES)):
                    fresh.append(o)
            yield book.get("key"), m, fresh


def winner_prices(event):
    """bookie -> (odds on home player, odds on away player)."""
    out = {}
    for book, _, outcomes in markets_of(event, "h2h"):
        price = {}
        for o in outcomes:
            side = o.get("side") or {normalise(event["home_team"]): "home",
                                     normalise(event["away_team"]): "away"}.get(normalise(o.get("name")))
            price[side] = decimal_odds(o)
        if price.get("home") and price.get("away"):
            margin = 1 / price["home"] + 1 / price["away"] - 1
            if -0.03 < margin < 0.15:   # outside this it's an empty exchange or a mistake, not a real price
                out[book] = (price["home"], price["away"])
    return out


def one_player_only(event, m):
    """Is this market about a set, or one player's games, rather than the whole match?"""
    text = f" {normalise(m.get('description') or '')} "
    named = [f" {normalise(event[side]).split()[-1]} " in text for side in ("home_team", "away_team")]
    return named[0] != named[1] or bool(re.search(r" (set|sets) ", text))


def main_lines(event, market, lowest=0.0):
    """bookie -> (line, over odds, under odds): its main line, or the most even one if it doesn't say."""
    found = {}
    for book, m, outcomes in markets_of(event, market):
        if market == "totals" and one_player_only(event, m):
            continue
        by_line = {}
        for o in outcomes:
            side = str(o.get("name") or "").strip().lower().split(" ")[0]
            if side in ("over", "under") and o.get("point") is not None and float(o["point"]) >= lowest:
                by_line.setdefault(float(o["point"]), {})[side] = decimal_odds(o)
        for line, p in by_line.items():
            if "over" in p and "under" in p and -0.03 < 1 / p["over"] + 1 / p["under"] - 1 < 0.25:
                rank = (m.get("line_type") != "main", abs(1 / p["over"] - 1 / p["under"]))
                if book not in found or rank < found[book][0]:
                    found[book] = (rank, (line, p["over"], p["under"]))
    return {b: v for b, (_, v) in found.items()}


def ace_lines(event):
    return main_lines(event, "total_aces")


def game_lines(event):
    """Total games in the match. Lines under 12 can't be that (sets, or one set's games), and quarter lines
    (22.25) split the stake, so both are left out."""
    return {b: q for b, q in main_lines(event, "totals", 12.0).items() if q[0] * 2 == int(q[0] * 2)}


def get_board(key):
    """One entry per upcoming match: the event plus its match winner prices, ace lines and total games lines."""
    board = {}
    for market, books, reader, slot in (("h2h", AU_BOOKS + SHARP, winner_prices, "winner"),
                                        ("total_aces", None, ace_lines, "aces"),
                                        ("totals", GAMES_BOOKS, game_lines, "games")):
        try:
            events = fetch(key, market, books)
        except (RuntimeError, requests.RequestException) as e:
            if slot != "games":
                raise
            print(f"  No total games lines this time ({str(e)[:100]}). The rest is fine.")   # never cost the others
            continue
        for e in events:
            if why_not(e) in ("", UNNAMED):   # unnamed ones are kept in case a bookie names them later
                item = board.setdefault(str(e["id"]), {"event": e, "winner": {}, "aces": {}, "games": {}})
                item[slot] = reader(e)
    return board


def save_snapshot(board):
    """Keep every price seen, in case we want to test something else later."""
    os.makedirs(SNAPSHOTS, exist_ok=True)
    with gzip.open(os.path.join(SNAPSHOTS, f"{now_utc():%Y-%m-%d}.jsonl.gz"), "at", encoding="utf-8") as f:
        for eid, x in board.items():
            if x["winner"] or x["aces"] or x["games"]:
                e = x["event"]
                f.write(json.dumps({"seen": stamp(now_utc()), "id": eid, "start": e["commence_time"],
                                    "tournament": e.get("tournament"), "a": e["home_team"], "b": e["away_team"],
                                    "winner": x["winner"], "aces": x["aces"], "games": x["games"]}) + "\n")


# ---------------------------------------------------------------- matching names, pricing

def meetings(df, a, b, start, place):
    """These two players' matches at tournaments that began in the 3 weeks before start, oldest first."""
    day = pd.Timestamp(start.date())
    late = 7 if is_united_cup(place) else 2   # the data dates the United Cup up to a few days after it starts
    recent = df[(df["date"] >= day - pd.Timedelta(days=21)) & (df["date"] <= day + pd.Timedelta(days=late))]
    return recent[((recent["winner_id"] == a) & (recent["loser_id"] == b))
                  | ((recent["winner_id"] == b) & (recent["loser_id"] == a))]


class Models:
    """Results, ratings and the models, loaded once and reloaded only when new results arrive."""
    def __init__(self):
        self.loaded = None

    def refresh(self):
        version = os.path.getmtime(OUT_FILE) if os.path.exists(OUT_FILE) else 0
        if version == self.loaded:
            return
        print("Working out ratings from all results (about a minute)...")
        self.df = load_matches()
        self.params = {**DEFAULT_PARAMS, **(load_params() or {})}
        self.players = run_elo(self.df, self.params)[1]
        self.speeds = court_speeds(self.df)
        self.ace_model = None
        if os.path.exists(MODEL_FILE):
            with open(MODEL_FILE) as f:
                self.ace_model = json.load(f)
            self.ace_players = run_elo(self.df, ELO_PARAMS)[1]
            self.profiles = ace_features(self.df)[1]
        else:
            print("No aces model yet, so aces lines aren't being logged. Stop this, run  python aces_evaluate.py  "
                  "once, then start it again.")
        self.games_model = None
        if os.path.exists(GAMES_FILE):
            with open(GAMES_FILE) as f:
                self.games_model = json.load(f)
            self.games_players = run_elo(self.df, games_model.ELO_PARAMS)[1]
            self.games_ratings = games_model.games_features(self.df, games_model.total_games(self.df))[1]
        else:
            print("No total games model yet, so those lines aren't being logged. Stop this, run  "
                  "python games_evaluate.py  once, then start it again.")
        newest = self.df["date"].max()
        active = self.df[self.df["date"] >= newest - pd.Timedelta(days=400)]
        self.active = set(active["winner_id"]) | set(active["loser_id"])
        ev = self.df[(self.df["date"] >= newest - pd.Timedelta(days=1200)) & self.df["level"].isin(["ATP tour", "Masters", "Grand Slam", "Tour finals", "Challenger"])]
        self.events = ev[["tourney_name", "surface", "level", "date"]].drop_duplicates()
        self.loaded = version

    def player(self, name, fixes):
        """(player, None) or (None, why not). Exact name, or the same words in another order ("Bu Yunchaokete"),
        or one active player whose name contains all of these words or the other way round ("Roberto Cid" and
        "Roberto Cid Subervi"). Two with the same name are fine if only one still plays. The rest are refused."""
        name = fixes.get(normalise(name), name)
        found, err = find_player(self.players, name)
        if found:
            return found, None
        if err.startswith("More than one"):   # fine if only one of them has played in the last 13 months
            now = [self.players[i] for i in self.active if normalise(self.players[i].name) == normalise(name)]
            return (now[0], None) if len(now) == 1 else (None, f"two players in the data are called {name}")
        words = set(normalise(str(name).replace(",", " ")).split())
        if len(words) < 2:
            return None, f"{name} not in the results data"
        same, part = [], []
        for pid, pl in self.players.items():
            w = set(normalise(pl.name).split())
            if w == words:
                same.append(pl)
            elif pid in self.active and len(w) > 1 and (words < w or w < words):
                part.append(pl)
        hits = same or part
        if len(hits) == 1:
            return hits[0], None
        return None, f"{name} not in the results data" if not hits else f"{name} could be more than one player"

    def tournament(self, name, tour, when, fixes):
        """(name in our data, surface, level) from the edition nearest this time of year, or None."""
        def clean(x):
            """'Rome Masters' and 'ATP Rome' -> 'rome'. Slams keep their names ('us open')."""
            x = court_name(x)
            return x if x in ("us open", "australian open") else " ".join(re.sub(r"\b(masters|atp|open)\b", " ", x).split())
        feed = fixes.get(normalise(name), name)
        if feed.strip().lower() in ("hard", "clay", "grass"):
            return name, feed.strip().capitalize(), "Challenger" if tour == "Challenger" else "ATP tour"
        slam = next((s for s in ("australian open", "us open", "roland garros", "french open", "wimbledon")
                     if s in normalise(feed) and tour == "ATP"), None)
        text = f" {slam or clean(feed.split(',')[0])} "   # "Kosice, Slovakia" -> "kosice"
        for other, ours in OTHER_NAMES.items():
            text = text.replace(f" {other} ", f" {ours} ")
        ev = self.events[(self.events["level"] == "Challenger") == (tour == "Challenger")]
        best = 0
        choices = []
        for r in ev.itertuples(index=False):
            key = clean(r.tourney_name)
            if key and f" {key} " in text and len(key) >= best:
                if len(key) > best:
                    best, choices = len(key), []
                # Best is an edition being played now, then the same time of year (some cities host on two
                # surfaces), then the newest.
                away = (pd.Timestamp(when.date()) - r.date).days
                season = min(away % 365, 365 - away % 365)
                current = 0 <= away <= 16
                choices.append((not current, season // 21, away, r.tourney_name, r.surface, r.level))
        return min(choices)[3:] if choices else None

    def price(self, item, fixes):
        """Everything the log needs about one match, or a string saying why it was skipped.
        None means it isn't a match we want at all."""
        e = item["event"]
        start = parse_time(e["commence_time"])
        a, why_a = self.player(e["home_team"], fixes)
        b, why_b = self.player(e["away_team"], fixes)
        if not e.get("tour") and (why_a or why_b) or e.get("tour") == "Team" and why_a and why_b:
            return None   # women, countries or small events: nothing to look into
        if not e.get("tour") or not e.get("tournament"):
            return "the feed hasn't named the tournament"
        t = self.tournament(e["tournament"], e["tour"], start, fixes)
        if t is None:
            return f"tournament '{e['tournament']}' not in the results data, so the surface is unknown"
        name, surface, level = t
        if why_a or why_b:
            return "; ".join(w for w in (why_a, why_b) if w)
        if a is b:
            return "both names point to the same player"
        speed, _ = choose_speed(self.df, SimpleNamespace(speed=None, tournament=name), surface, self.speeds)
        p_a, _ = chance_a_wins(self.players, self.params, a, b, surface, speed, start.date())
        return {"a": a, "b": b, "id_a": int(b_id(self.players, a)), "id_b": int(b_id(self.players, b)),
                "met": len(meetings(self.df, b_id(self.players, a), b_id(self.players, b), start, name)),
                "tournament": name, "surface": surface, "level": level, "speed": speed, "p_a": float(p_a),
                "start": start, "best_of": 5 if level == "Grand Slam" and not e.get("qualifying") else 3}

    def aces(self, x):
        """(average, spread, why it's not a bet) for total aces. Same steps as price_aces.py."""
        a, b = self.ace_players[x["id_a"]], self.ace_players[x["id_b"]]
        event, _, before = this_event(self.df, x["tournament"], x["surface"], self.profiles)
        speed = x["speed"] if before is None else before
        mu, r = predict_aces(self.ace_model, self.ace_players, self.profiles, a, b, x["surface"], x["best_of"],
                             speed, event)
        thin = [pl.name for pl, i in ((a, x["id_a"]), (b, x["id_b"])) if self.profiles[i].n < MIN_STATS]
        return mu, r, f"too few ace stats: {', '.join(thin)}" if thin else ""

    def games(self, x):
        """(chance of every total, why it's not a bet) for total games."""
        day = pd.Timestamp(x["start"].date())
        days = 16 if x["level"] in NO_BET_LEVELS else 6    # 7 or more could be last week's event in the same city
        now = self.df[(self.df["date"] >= day - pd.Timedelta(days=days)) & (self.df["date"] <= day)
                      & (self.df["surface"] == x["surface"])]
        now = now[now["tourney_name"].map(court_name) == court_name(x["tournament"])]
        event = now["tourney_id"].iloc[-1] if len(now) else None      # set if the event has already begun
        f = games_model.match_features(self.games_ratings, x["id_a"], x["id_b"], x["tournament"], x["surface"], event)
        a, b = self.games_players[x["id_a"]], self.games_players[x["id_b"]]
        w = games_model.ELO_PARAMS["surface_weight"]
        row = pd.DataFrame([{**f, "surface": x["surface"], "level": x["level"], "best_of": x["best_of"],
                             "court_speed": x["speed"] if event is None else now["court_speed"].iloc[-1],
                             "gap": (a.blended(x["surface"], w) - b.blended(x["surface"], w)) / 400.0}])
        thin = "" if f["n"] >= MIN_STATS else "too few serve stats"
        return games_model.predict(self.games_model, row)[0], thin


# ---------------------------------------------------------------- the rows

def winner_row(eid, x, prices):
    a, b, p_a = x["a"], x["b"], x["p_a"]
    au = {k: v for k, v in prices.items() if k in AU_BOOKS}
    row = {"event_id": eid, "start_utc": stamp(x["start"]), "logged_utc": stamp(now_utc()),
           "hours_before": round((x["start"] - now_utc()).total_seconds() / 3600, 1), "tournament": x["tournament"],
           "court": court_name(x["tournament"]), "level": x["level"], "surface": x["surface"], "player_a": a.name,
           "player_b": b.name, "id_a": x["id_a"], "id_b": x["id_b"], "met_lately": x["met"], "model_p_a": round(p_a, 4), "bet_on": "",
           "result": ""}
    betfair = prices.get("betfair_ex")
    if betfair:
        row["betfair_a"], row["betfair_b"] = betfair
    if not au:
        return {**row, "no_bet_reason": "no Australian price"}
    for i, side in enumerate("ab"):
        book = max(au, key=lambda k: au[k][i])
        row[f"bookie_{side}"], row[f"odds_{side}"] = book, au[book][i]

    evs = expected_value(p_a, row["odds_a"]), expected_value(1 - p_a, row["odds_b"])
    i = 0 if evs[0] >= evs[1] else 1
    _, meetings, wins_a = a.h2h.get(x["id_b"], [0.0, 0, 0])
    behind = (meetings - 2 * wins_a) * (1 if i == 0 else -1)
    ages = [pl.age_on(x["start"].date()) for pl in (a, b)]
    checks = [(evs[i] <= MATCH_MIN_EV, f"EV {evs[i]:+.0%}"),
              (x["level"] in NO_BET_LEVELS, x["level"]),
              (None in ages, "age unknown"),
              (any(g is not None and g > MAX_AGE for g in ages), f"over {MAX_AGE}"),
              (min(a.matches, b.matches) < MIN_MATCHES_TO_BET, "too few rated matches"),
              (behind >= H2H_ALERT, "head to head"),
              (not betfair, "no Betfair price"),
              (bool(betfair) and row["odds_" + "ab"[i]] < betfair[i], "Betfair pays more")]
    reasons = [text for bad, text in checks if bad]
    row["no_bet_reason"] = "; ".join(reasons)
    row["bet_on"] = "" if reasons else "AB"[i]
    return row


def aces_row(eid, x, mu, r, thin, book, quote):
    line, over_odds, under_odds = quote
    over, under = float(prob_over(mu, r, line)), float(prob_under(mu, r, line))
    p_over = over / (over + under)
    gap = abs(p_over - remove_margin(over_odds, under_odds)[0])
    evs = {"over": over * (over_odds - 1) - under, "under": under * (under_odds - 1) - over}
    side = max(evs, key=evs.get)
    reasons = [text for bad, text in ((evs[side] <= MIN_EDGE, f"EV {evs[side]:+.0%}"),
                                      (gap > MAX_GAP, f"model and bookie {gap:.0%} apart"),
                                      (bool(thin), thin)) if bad]
    return {"event_id": eid, "start_utc": stamp(x["start"]), "logged_utc": stamp(now_utc()),
            "hours_before": round((x["start"] - now_utc()).total_seconds() / 3600, 1),
            "tournament": x["tournament"], "court": court_name(x["tournament"]), "level": x["level"],
            "surface": x["surface"], "best_of": x["best_of"], "player_a": x["a"].name, "player_b": x["b"].name, "id_a": x["id_a"],
            "id_b": x["id_b"], "met_lately": x["met"], "model_average": round(mu, 2), "model_spread": round(r, 3), "bookie": book,
            "line": line, "odds_over": over_odds, "odds_under": under_odds, "model_p_over": round(p_over, 4),
            "bet_on": "" if reasons else side, "no_bet_reason": "; ".join(reasons), "total_aces": ""}


def games_chances(p, line):
    """(over, under) from the chance of every total. What's left is landing on the line: money back."""
    k = np.arange(len(p))
    return float(p[k > line].sum()), float(p[k < line].sum())


def pack(p):
    return " ".join(f"{k}:{v:.5f}" for k, v in enumerate(p) if v >= 0.00001)


def unpack(text):
    p = np.zeros(66)
    for part in str(text).split():
        k, v = part.split(":")
        p[int(k)] = float(v)
    return p


def games_row(eid, x, p, thin, book, quote, when):
    line, over_odds, under_odds = quote
    over, under = games_chances(p, line)
    p_over = over / (over + under)
    gap = abs(p_over - remove_margin(over_odds, under_odds)[0])
    evs = {"over": over * (over_odds - 1) - under, "under": under * (under_odds - 1) - over}
    side = max(evs, key=evs.get)
    reasons = [text for bad, text in ((evs[side] <= MIN_EDGE, f"EV {evs[side]:+.0%}"),
                                      (gap > MAX_GAP, f"model and bookie {gap:.0%} apart"),
                                      (bool(thin), thin)) if bad]
    return {"event_id": eid, "bet_time": when, "start_utc": stamp(x["start"]), "logged_utc": stamp(now_utc()),
            "hours_before": round((x["start"] - now_utc()).total_seconds() / 3600, 1), "tournament": x["tournament"],
            "court": court_name(x["tournament"]), "level": x["level"], "surface": x["surface"], "best_of": x["best_of"],
            "player_a": x["a"].name, "player_b": x["b"].name, "id_a": str(x["id_a"]), "id_b": str(x["id_b"]),
            "met_lately": x["met"], "model_average": round(float(p @ np.arange(len(p))), 2), "bookie": book, "line": line,
            "odds_over": over_odds, "odds_under": under_odds, "model_p_over": round(p_over, 4),
            "bet_on": "" if reasons else side, "no_bet_reason": "; ".join(reasons), "total_games": "",
            "model_chances": pack(p)}


def update_close(row, item, kind):
    """Overwrite the closing price with today's latest. Called only before the match starts."""
    start = parse_time(item["event"]["commence_time"])
    if kind == "winner":
        new = {f"close_{n}_{s}": item["winner"][book][i] for n, book in (("betfair", "betfair_ex"),
               ("pinnacle", "pinnacle")) if book in item["winner"] for i, s in enumerate("ab")}
    else:
        quote = item[kind].get(row["bookie"])
        new = dict(zip(("close_line", "close_over", "close_under"), quote)) if quote else {}
    row["start_utc"] = stamp(start)   # starts get moved
    if new:
        if kind == "winner":          # don't mix one bookie's old price with another's new one
            for c in ("close_betfair_a", "close_betfair_b", "close_pinnacle_a", "close_pinnacle_b"):
                row[c] = ""
        row.update(new)
        row["close_mins_before"] = round((start - now_utc()).total_seconds() / 60)


def settle(rows, kind, df):
    """Fill in results from the results data. Returns how many were filled in."""
    column, done, now = {"winner": "result", "aces": "total_aces", "games": "total_games"}[kind], 0, now_utc()
    for row in rows:
        start = parse_time(row["start_utc"])
        if row.get(column) or start > now:
            continue
        a = int(row["id_a"])
        m = meetings(df, a, int(row["id_b"]), start, row["court"])
        # Only a meeting that wasn't in the data when we logged this one, at the same place. They can meet two
        # weeks running, and the same city often hosts two events back to back ("Bengaluru 2", "Bengaluru 3").
        m = m.iloc[int(row["met_lately"]):]
        oldest = pd.Timestamp(start.date()) - pd.Timedelta(days=16 if row["level"] in NO_BET_LEVELS else 8)
        here = [bool(set(court_name(n).split()) & set(row["court"].split())) for n in m["tourney_name"]]
        m = m[np.array(here, dtype=bool) & (m["date"] >= oldest).to_numpy()]
        value = ""
        if len(m):
            m = m.iloc[0]
            if m["retired"]:
                value = "void"
            elif kind == "winner":
                value = "A" if m["winner_id"] == a else "B"
            elif kind == "games":
                total = games_model.total_games(m.to_frame().T)[0]
                value = int(total) if total == total else ""
            elif m["w_ace"] == m["w_ace"] and m["l_ace"] == m["l_ace"] and m["w_svpt"] > 0:
                value = int(m["w_ace"] + m["l_ace"])
        if value == "" and now - start > dt.timedelta(days=GIVE_UP_DAYS):
            value = "missing"
        if value != "":
            row[column] = value
            done += 1
    return done


def find_row(rows, item):
    """The rows already logged for this match, even if PropLine has merged or renumbered it."""
    e = item["event"]
    ids = {str(e["id"])} | {str(i) for i in e.get("merged_from_event_ids") or []}
    return [r for r in rows if r["event_id"] in ids]


def best_aces(rows):
    """At most one aces bet per match, at the bookie with the best value: event_id -> (value, row, over?, odds)."""
    best = {}
    for r in rows:
        if r["bet_on"]:
            over = r["bet_on"] == "over"
            p, odds = num(r["model_p_over"]), num(r["odds_over" if over else "odds_under"])
            value = (p if over else 1 - p) * odds
            if r["event_id"] not in best or value > best[r["event_id"]][0]:
                best[r["event_id"]] = (value, r, over, odds)
    return best


def games_bets(rows, books):
    """At most one total games bet per match and bet time, at the best value among these bookies."""
    best = {}
    for r in rows:
        if r["bet_on"] and r["bookie"] in books:
            over = r["bet_on"] == "over"
            p, odds = num(r["model_p_over"]), num(r["odds_over" if over else "odds_under"])
            value, key = (p if over else 1 - p) * odds, (r["event_id"], r["bet_time"])
            if key not in best or value > best[key][0]:
                best[key] = (value, r, over, odds)
    return best


def describe_bets(matches, aces, games=()):
    """[(start, headline, details)] for the paper bets in these rows, soonest match first."""
    bets = []
    for r in matches:
        if r["bet_on"]:
            side = r["bet_on"].lower()
            p = num(r["model_p_a"]) if side == "a" else 1 - num(r["model_p_a"])
            odds, betfair = num(r[f"odds_{side}"]), num(r[f"betfair_{side}"])
            least = max((1 + MATCH_MIN_EV) / p, betfair)
            bets.append((r, f"{r[f'player_{side}']} to win", r[f"bookie_{side}"], odds, p, p * odds - 1, least,
                         f"Betfair was {betfair:.2f}."))
    for _, r, over, odds in best_aces(aces).values():
        mu, spread, line = num(r["model_average"]), num(r["model_spread"]), num(r["line"])
        win, lose = float(prob_over(mu, spread, line)), float(prob_under(mu, spread, line))
        if not over:
            win, lose = lose, win
        bets.append((r, f"{'Over' if over else 'Under'} {line:g} total aces", r["bookie"], odds, win / (win + lose),
                     win * (odds - 1) - lose, 1 + (MIN_EDGE + lose) / win, f"Model average {mu:.1f} aces."))
    latest = {}      # one per match: the most recent price that was a bet
    for (event, _), found in games_bets(games, AU_BOOKS).items():
        if event not in latest or num(found[1]["hours_before"]) < num(latest[event][1]["hours_before"]):
            latest[event] = found
    for _, r, over, odds in latest.values():
        win, lose = games_chances(unpack(r["model_chances"]), num(r["line"]))
        if not over:
            win, lose = lose, win
        bets.append((r, f"{'Over' if over else 'Under'} {num(r['line']):g} total games", r["bookie"], odds,
                     win / (win + lose), win * (odds - 1) - lose, 1 + (MIN_EDGE + lose) / win,
                     f"Model average {num(r['model_average']):.1f} games."))
    out = []
    for r, pick, book, odds, p, ev, least, note in bets:
        start = parse_time(r["start_utc"])
        local = start.astimezone().strftime("%a %d %b, %I:%M %p").replace(", 0", ", ")   # this Mac's time zone
        where = book if book in AU_BOOKS else f"{book} (not an Australian bookie)"
        least = math.ceil(least * 100 - 1e-9) / 100
        out.append((start, f"{pick} @ {odds:.2f}, {book}",
                    f"  PAPER BET: {pick}\n"
                    f"    {r['player_a']} v {r['player_b']}, {r['tournament']}. Starts {local} (your time)\n"
                    f"    {where}: {odds:.2f} when logged. Only a bet at {least:.2f} or better.\n"
                    f"    Model chance {p:.0%}, EV {ev:+.0%}. {note}"))
    return sorted(out, key=lambda b: b[0])


def pop_up(title, text):
    """Mac notification. Never stops the logger if it doesn't work."""
    if sys.platform != "darwin":
        return
    script = ["on run argv", 'display notification (item 2 of argv) with title (item 1 of argv) sound name "Glass"',
              "end run"]
    try:
        subprocess.run(["osascript"] + [x for line in script for x in ("-e", line)] + [title, text], timeout=20,
                       check=False, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        pass


def announce(matches, aces, games=()):
    bets = describe_bets(matches, aces, games)
    if not bets:
        return
    print(f"\n*** {len(bets)} NEW PAPER BET{'S' if len(bets) > 1 else ''} (no proven edge yet) ***")
    for _, _, details in bets:
        print(details)
    print(flush=True)
    if len(bets) <= 3:
        for _, headline, _ in bets:
            pop_up("New paper bet", headline)
    else:
        pop_up(f"{len(bets)} new paper bets", "See the Terminal window, or run auto_log.py --bets")


def show_bets():
    now = now_utc()
    matches, aces, games = ([r for r in read_rows(path) if parse_time(r["start_utc"]) > now]
                            for path in (MATCH_LOG, ACES_LOG, GAMES_LOG))
    bets = describe_bets(matches, aces, games)
    print(f"{len(bets)} paper bets on matches that haven't started ({len({r['event_id'] for r in matches + aces + games})} "
          "upcoming matches logged so far)\n")
    for _, _, details in bets:
        print(details + "\n")
    if bets:
        print("These are the odds when each match was logged, so check the price now. There's no proven edge yet.")


def one_pass(key, models):
    """Everything that happens every 10 minutes."""
    board = get_board(key)
    save_snapshot(board)
    matches, aces, games = read_rows(MATCH_LOG), read_rows(ACES_LOG), read_rows(GAMES_LOG)
    fixes = {normalise(r["feed_name"]): r["data_name"] for r in read_rows(NAMES)}
    skipped = {r["event_id"]: r for r in read_rows(SKIPPED)}
    added = [0, 0, 0]
    old_matches, old_aces, old_games = len(matches), len(aces), len(games)
    told = {r["event_id"] for r in aces if r["bet_on"]}   # one aces alert per match, even if more bookies join in
    told_games = {e for e, _ in games_bets(games, AU_BOOKS)}

    for eid, item in board.items():
        hours = (parse_time(item["event"]["commence_time"]) - now_utc()).total_seconds() / 3600
        mine, my_aces, my_games = find_row(matches, item), find_row(aces, item), find_row(games, item)
        if hours <= LOG_WITHIN_HOURS:
            books = item["winner"]
            ready = "betfair_ex" in books and any(b in books for b in AU_BOOKS)
            need_winner = not mine and (ready or (books and hours <= STOP_WAITING_HOURS))
            need_aces = [b for b in item["aces"] if models.ace_model and b not in {r["bookie"] for r in my_aces}]
            when = next((k for k, (far, near) in GAMES_TIMES.items() if near <= hours <= far), None)
            have = {(r["bookie"], r["bet_time"]) for r in my_games}
            need_games = [b for b in item["games"] if models.games_model and when and (b, when) not in have]
            if need_winner or need_aces or need_games:
                x = models.price(item, fixes)
                if x is None:
                    pass
                elif isinstance(x, str):
                    e = item["event"]
                    skipped[eid] = {"event_id": eid, "start_utc": stamp(parse_time(e["commence_time"])),
                                    "tournament": e.get("tournament"), "player_a": e["home_team"],
                                    "player_b": e["away_team"], "reason": x}
                else:
                    skipped.pop(eid, None)
                    pair = {str(x["id_a"]), str(x["id_b"])}

                    def twin(r):   # the same match listed twice under different numbers
                        gap = parse_time(r["start_utc"]) - x["start"]
                        return {r["id_a"], r["id_b"]} == pair and abs(gap) < dt.timedelta(days=2)
                    if need_winner and not any(twin(r) for r in matches):
                        mine = [{**winner_row(eid, x, books), "id_a": str(x["id_a"]), "id_b": str(x["id_b"])}]
                        matches += mine
                        added[0] += 1
                    if need_aces:
                        mu, r, thin = models.aces(x)
                        for book in need_aces:
                            if not any(twin(q) and q["bookie"] == book for q in aces):
                                row = aces_row(eid, x, mu, r, thin, book, item["aces"][book])
                                row.update(id_a=str(x["id_a"]), id_b=str(x["id_b"]))
                                aces.append(row)
                                my_aces.append(row)
                                added[1] += 1
                    if need_games:
                        p, thin = models.games(x)
                        for book in need_games:
                            if not any(twin(q) and (q["bookie"], q["bet_time"]) == (book, when) for q in games):
                                row = games_row(eid, x, p, thin, book, item["games"][book], when)
                                games.append(row)
                                my_games.append(row)
                                added[2] += 1
        for r in mine:
            update_close(r, item, "winner")
        for r in my_aces:
            update_close(r, item, "aces")
        for r in my_games:
            update_close(r, item, "games")

    settled = (settle(matches, "winner", models.df) + settle(aces, "aces", models.df)
               + settle(games, "games", models.df))
    write_rows(MATCH_LOG, MATCH_COLUMNS, matches)
    write_rows(ACES_LOG, ACES_COLUMNS, aces)
    write_rows(GAMES_LOG, GAMES_COLUMNS, games)
    write_rows(SKIPPED, ["event_id", "start_utc", "tournament", "player_a", "player_b", "reason"], skipped.values())
    print(f"{dt.datetime.now():%a %H:%M}  {len(board)} upcoming matches with odds. Logged {added[0]} new matches, "
          f"{added[1]} aces lines and {added[2]} total games lines, filled in {settled} results. "
          f"Total so far: {len(matches)} matches, {len(aces)} aces lines, {len(games)} total games lines.", flush=True)
    announce(matches[old_matches:], [r for r in aces[old_aces:] if r["event_id"] not in told],
             [r for r in games[old_games:] if r["event_id"] not in told_games])


def run_forever(key, once=False):
    os.makedirs(TRACKING, exist_ok=True)
    lock = open(os.path.join(TRACKING, ".auto_log.lock"), "w")
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except OSError:
        raise SystemExit("auto_log.py is already running in another window.")
    if sys.platform == "darwin" and not once:
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])   # no dozing off while this runs
    if not once:
        print("Running. Leave this window open, and press Ctrl+C to stop. Stopping and restarting is safe.\n")
    models, tried = Models(), 0.0
    while True:
        try:
            if time.time() - tried > RESULTS_EVERY_HOURS * 3600:
                tried = time.time()
                update_if_old(RESULTS_EVERY_HOURS)
            models.refresh()
            one_pass(key, models)
        except Exception as e:   # no internet after waking, a strange answer: one bad check mustn't end the run
            print(f"{dt.datetime.now():%a %H:%M}  Missed a check ({type(e).__name__}: {str(e)[:150]}). Trying again soon.",
                  flush=True)
            if once:
                raise SystemExit(1)
        if once:
            return
        until = time.time() + EVERY_MINUTES * 60
        while time.time() < until:   # short naps, so it notices the time straight after the Mac wakes
            time.sleep(15)


# ---------------------------------------------------------------- setup, check, report

def setup():
    print("Get a free key at https://prop-line.com (no card needed), then paste it here.\n"
          "Nothing shows on screen while you paste. That's normal.")
    key = getpass.getpass("Key: ").strip()
    if not key:
        raise SystemExit("Nothing pasted, so nothing was saved.")
    fetch(key, "h2h", ["pinnacle"])   # stops here if the key is refused
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key)
    os.chmod(KEY_FILE, 0o600)
    print(f"The key works. Saved in {KEY_FILE}, outside this folder. Next:  python auto_log.py --check")


def check(key):
    """What can this key actually see right now?"""
    h2h, aces = fetch(key, "h2h", AU_BOOKS + SHARP), fetch(key, "total_aces")
    games = fetch(key, "totals")     # every bookie here, though only GAMES_BOOKS get logged
    everything = fetch(key, "h2h")   # every bookie, to see what we might be missing
    groups = {}
    for e in everything:
        groups.setdefault((str(e.get("tour") or "no label"), why_not(e) or "WANTED"), []).append(e)
    print(f"\nWHAT'S IN THE FEED (every bookie): {len(everything)} tennis events. Time now: {stamp(now_utc())} UTC")
    for (tour, reason), events in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(events):4d}  {tour}: {reason}")
        for e in events[:2]:
            print(f"          e.g. {e.get('home_team')} v {e.get('away_team')}, {e.get('tournament')}, "
                  f"starts {e.get('commence_time')}, books: "
                  + ", ".join(sorted(str(b.get("key")) for b in e.get("bookmakers") or [])[:8]))
    for label, events, reader in (("MATCH WINNER, bookies we use", h2h, winner_prices), ("TOTAL ACES", aces, ace_lines),
                                  ("TOTAL GAMES, every bookie", games, game_lines)):
        good = [e for e in events if wanted(e)]
        print(f"\n{label}: {len(events)} tennis events in the feed, {len(good)} are ATP, Challenger or United Cup singles "
              "that haven't started")
        count = {}
        for e in good:
            for book in reader(e):
                count.setdefault(book, {}).setdefault(e["tour"], []).append(e)
        for book, tours in sorted(count.items(), key=lambda kv: -sum(map(len, kv[1].values()))):
            print(f"  {book:16s} " + ", ".join(f"{len(v)} {t}" for t, v in sorted(tours.items())))
        if not count:
            print("  No usable prices right now.")
        for e in [e for e in good if reader(e)][:2]:
            print(f"  e.g. {e['home_team']} v {e['away_team']}, {e.get('tournament')}: {reader(e)}")
    print("\nTournament names: " + "; ".join(sorted({str(e.get("tournament")) for e in h2h + aces if wanted(e)})))
    print("\nCopy everything above into the chat and Claude can tell you whether it covers what you need.")


def average(x):
    """'+2.1% (likely range -0.3% to +4.5%)' from a list of numbers."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return "not enough yet"
    m, e = x.mean(), 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    return f"{m:+.1%} (likely range {m - e:+.1%} to {m + e:+.1%})"


def log_loss(p_won):
    return -float(np.mean(np.log(np.clip(p_won, 1e-6, 1))))


def fair_close_over(r):
    """The closing market's chance of over at the line WE took. If the line moved, find the average number of aces
    (or the lean in total games) the closing price implies (with our model's spread), then read our line off that."""
    p = remove_margin(num(r["close_over"]), num(r["close_under"]))[0]
    ours, close, spread = num(r["line"]), num(r["close_line"]), num(r.get("model_spread"))
    if ours == close:
        return p
    if "model_chances" in r:       # total games: lean the model's chances until they agree with the closing price
        base = unpack(r["model_chances"])

        def leaned(c, line):
            q = base * np.exp(c * (np.arange(len(base)) - 25))
            o, u = games_chances(q, line)
            return o / (o + u) if o + u > 0 else float("nan")
        try:
            return leaned(brentq(lambda c: leaned(c, close) - p, -1.5, 1.5), ours)
        except ValueError:
            return float("nan")

    def share(mu, line):
        o, u = float(prob_over(mu, spread, line)), float(prob_under(mu, spread, line))
        return o / (o + u)
    try:
        return share(brentq(lambda mu: share(mu, close) - p, 0.2, 90), ours)
    except ValueError:
        return float("nan")


def caught(r, column):
    return num(r.get(column)) > 1 and num(r.get("close_mins_before")) <= CLOSE_WITHIN_MINUTES


def report_games():
    now, every = now_utc(), read_rows(GAMES_LOG)
    done = [r for r in every if num(r["total_games"]) >= 0]
    print(f"\nTOTAL GAMES: {len(every)} prices on {len({r['event_id'] for r in every})} matches, {len(done)} finished")
    for title, books in (("Australian bookies", AU_BOOKS), ("Pinnacle (only to judge the model, you can't bet there)",
                                                            ["pinnacle"])):
        rows = [r for r in every if r["bookie"] in books]
        if not rows:
            print(f"  {title}: nothing logged yet")
            continue
        print(f"  {title}:")
        for when in GAMES_TIMES:
            here = [r for r in rows if r["bet_time"] == when]
            scores = {}
            for r in here:
                total, line = num(r["total_games"]), num(r["line"])
                if total >= 0 and total != line:
                    m, k = num(r["model_p_over"]), remove_margin(num(r["odds_over"]), num(r["odds_under"]))[0]
                    scores.setdefault(r["event_id"], []).append([-math.log(v if total > line else 1 - v) for v in (m, k)])
            bets, clv, profit = games_bets(here, books), [], []
            for _, r, over, odds in bets.values():
                if parse_time(r["start_utc"]) <= now and caught(r, "close_over"):
                    p = fair_close_over(r)
                    if p == p:
                        clv.append(odds * (p if over else 1 - p) - 1)
                total, line = num(r["total_games"]), num(r["line"])
                if total >= 0:
                    profit.append(0.0 if total == line else odds - 1 if (total > line) == over else -1.0)
            print(f"    {when} out: {len({r['event_id'] for r in here})} matches, {len(bets)} paper bets")
            if scores:
                s = np.array([np.mean(v, axis=0) for v in scores.values()])
                print(f"      Accuracy on {len(s)} (log loss, lower is better): model {s[:, 0].mean():.4f}, "
                      f"bookie {s[:, 1].mean():.4f}")
            if clv:
                print(f"      CLV against the same bookie's closing line: {average(clv)} from {len(clv)} bets")
            if profit:
                print(f"      Return per $1: {average(profit)} from {len(profit)} finished bets")


def report():
    now = now_utc()
    rows = read_rows(MATCH_LOG)
    print(f"MATCH WINNER: {len(rows)} logged, {sum(r['result'] in ('A', 'B') for r in rows)} finished")
    started = [r for r in rows if parse_time(r["start_utc"]) <= now]
    closed = [r for r in started if caught(r, "close_betfair_a") or caught(r, "close_pinnacle_a")]
    if started:
        print(f"  Closing price caught for {len(closed)} of {len(started)} started matches"
              f" ({CLOSE_WITHIN_MINUTES} minutes or less before the start)")
    both = [r for r in rows if r["result"] in ("A", "B") and num(r["betfair_a"]) > 1]
    if both:
        won = [r["result"] == "A" for r in both]
        model = [num(r["model_p_a"]) for r in both]
        market = [remove_margin(num(r["betfair_a"]), num(r["betfair_b"]))[0] for r in both]
        print(f"  Accuracy on {len(both)} matches (log loss, lower is better): "
              f"model {log_loss(np.where(won, model, 1 - np.array(model))):.4f}, "
              f"Betfair when logged {log_loss(np.where(won, market, 1 - np.array(market))):.4f}")
    clv = {"betfair": [], "pinnacle": []}
    for r in closed:
        if r["bet_on"]:
            for source in clv:   # Betfair's close, or Pinnacle's where there's no Betfair price
                if caught(r, f"close_{source}_a"):
                    p = remove_margin(num(r[f"close_{source}_a"]), num(r[f"close_{source}_b"]))[0]
                    on_a = r["bet_on"] == "A"
                    clv[source].append(num(r["odds_a" if on_a else "odds_b"]) * (p if on_a else 1 - p) - 1)
                    break
    bets = [r for r in rows if r["bet_on"]]
    print(f"  Paper bets: {len(bets)}")
    for source, x in clv.items():
        if x:
            print(f"    CLV against {source.title()}'s close: {average(x)} from {len(x)} bets")
    profit = [(num(r["odds_" + r["bet_on"].lower()]) - 1) if r["result"] == r["bet_on"] else -1.0
              for r in bets if r["result"] in ("A", "B")]
    if profit:
        print(f"    Return per $1: {average(profit)} from {len(profit)} finished bets")

    rows = read_rows(ACES_LOG)
    done = [r for r in rows if num(r["total_aces"]) >= 0]
    print(f"\nTOTAL ACES: {len(rows)} lines on {len({r['event_id'] for r in rows})} matches, {len(done)} finished")
    started = [r for r in rows if parse_time(r["start_utc"]) <= now]
    closed = [r for r in started if caught(r, "close_over")]
    if started:
        print(f"  Closing line caught for {len(closed)} of {len(started)}")
    live = [r for r in done if num(r["total_aces"]) != num(r["line"])]
    if live:
        # Several bookies on one match are nearly the same evidence, so average them match by match first.
        scores = {}
        for r in live:
            over = num(r["total_aces"]) > num(r["line"])
            m, k = num(r["model_p_over"]), remove_margin(num(r["odds_over"]), num(r["odds_under"]))[0]
            scores.setdefault(r["event_id"], []).append((-math.log(m if over else 1 - m),
                                                         -math.log(k if over else 1 - k)))
        s = np.array([np.mean(v, axis=0) for v in scores.values()])
        print(f"  Accuracy on {len(s)} matches (log loss, lower is better): model {s[:, 0].mean():.4f}, "
              f"bookies {s[:, 1].mean():.4f}")
    by_match = best_aces(rows)
    print(f"  Paper bets: {len(by_match)} (at most one per match)")
    clv, profit = [], []
    for _, r, over, odds in by_match.values():
        if parse_time(r["start_utc"]) <= now and caught(r, "close_over"):
            p = fair_close_over(r)
            if p == p:
                clv.append(odds * (p if over else 1 - p) - 1)
        total, line = num(r["total_aces"]), num(r["line"])
        if total >= 0:
            profit.append(0.0 if total == line else odds - 1 if (total > line) == over else -1.0)
    if clv:
        print(f"    CLV against the same bookie's closing line: {average(clv)} from {len(clv)} bets")
    if profit:
        print(f"    Return per $1: {average(profit)} from {len(profit)} finished bets")

    report_games()

    missed = read_rows(SKIPPED)
    if missed:
        print(f"\nSKIPPED: {len(missed)} matches it couldn't identify. See tracking/auto_skipped.csv. The latest:")
        for r in missed[-3:]:
            print(f"  {r['player_a']} v {r['player_b']}: {r['reason']}")
    lost = sum(r["result"] == "missing" for r in read_rows(MATCH_LOG))
    if lost:
        print(f"\n{lost} matches never got a result (walkovers, or missing from the results data).")
    print("\nIf the whole likely range for CLV is above 0, that's a real sign of an edge. If it includes 0, keep going.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true", help="save your PropLine key")
    ap.add_argument("--check", action="store_true", help="show which bookies and matches the key can see")
    ap.add_argument("--once", action="store_true", help="do one check, then stop")
    ap.add_argument("--report", action="store_true", help="how the models are doing")
    ap.add_argument("--bets", action="store_true", help="list paper bets on matches that haven't started")
    ap.add_argument("--test-alert", action="store_true", help="show a test pop-up")
    args = ap.parse_args()
    if args.bets:
        show_bets()
    elif args.test_alert:
        pop_up("New paper bet", "This is only a test")
        print("Sent a test pop-up. If nothing appeared, open System Settings > Notifications, allow Script Editor (or "
              "Terminal), and check Focus is off. Bets always show in this window either way.")
    elif args.setup:
        setup()
    elif args.check:
        check(read_key())
    elif args.report:
        report()
    else:
        try:
            run_forever(read_key(), args.once)
        except KeyboardInterrupt:
            print("\nStopped. Everything so far is saved.")


if __name__ == "__main__":
    main()
