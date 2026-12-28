"""
STEP 4b: Is the model better than BETFAIR? (Challengers and ITF too.)

market_check.py tests the model against Pinnacle, but only on ATP tour
matches, because the free odds files stop there. Betfair's historical data
covers every tennis match Betfair traded, including Challengers and ITF
M15/M25, which is where this model is meant to make its money.

The data
--------
Betfair's free "BASIC" historical data (historicdata.betfair.com): for every
market, the last traded price (LTP) once a minute, plus the market's details
and result. You download it as a .tar file. Don't unpack it: this script reads
it as it is. Put it in a folder called "betfair" next to this script:

    tennis-model/betfair/data.tar

(Several .tar files in that folder are fine: they are all read.)

Then run:
    python betfair_check.py
or point it at a file somewhere else:
    python betfair_check.py ~/Downloads/data.tar

Run update_results.py first so the results data covers the same weeks as the
Betfair file (it adds ATP tour and Challenger results; see below for ITF).

What it does
------------
1. Reads every MATCH_ODDS market in the file (other market types, doubles and
   markets without a winner are skipped). For each match it takes the last
   price traded on each player just BEFORE the match went in-play, turns the
   two prices into probabilities that add up to 100%, and notes who won.
2. Finds both players in the model's data by name. This is the hard part:
   Betfair and the results data spell names differently. The script reports
   how many it matched and saves the ones it couldn't to
   outputs/betfair_unmatched_names.csv, so you can see what's being missed.
   Women's matches are on Betfair too: their players aren't in the (men's)
   data, so they simply drop out.
3. Prices every match with the model as it stood BEFORE that match: only
   results from earlier days are used (and never the match itself), exactly
   like betting on the day.
4. Compares log loss (lower is better) of the model and Betfair, split by
   level, with a 95% range that shows how much is just luck. Six weeks of
   data is not much, so expect wide ranges.
5. Blend test, like market_check.py: does mixing a bit of the model into
   Betfair's price beat Betfair alone? The weight is picked on one half of the
   period and scored on the other half, so it can't flatter itself.

Limits you should know about
----------------------------
* ITF M15/M25 results after 1 June 2026 aren't in the free data (see
  update_results.py). So for ITF matches the model is using ratings that are
  months old. That's a real handicap, and it's also exactly what you'd be
  betting with today. ITF matches can't be confirmed against results data, so
  they're labelled "ITF (probably)": both players are known, the match isn't
  in the results, and at least one player's latest result is at ITF level.
* Betfair's BASIC data doesn't say which tournament a market is, or the
  surface. Level and surface come from the results data when the match is in
  it; otherwise the surface is assumed to be hard (most of Nov-Dec is).
* A last traded price on a quiet ITF market can be stale or a one-off. Prices
  older than MAX_STALE_HOURS before the start are ignored.

Output files (in outputs/):
    betfair_check.csv               every priced match, model vs Betfair
    betfair_unmatched_names.csv     Betfair names that weren't found
"""

import bz2
import difflib
import glob
import json
import os
import re
import sys
import tarfile
import unicodedata

import numpy as np
import pandas as pd

from elo_model import (DEFAULT_PARAMS, HERE, OUTPUT_DIR, TYPICAL_SPEED, load_matches, load_params, rule_adjustment,
                       run_elo, win_probability)
from market_check import BLEND_WEIGHTS, blend, bootstrap_interval, clip, per_match_loss

BETFAIR_DIR = os.path.join(HERE, "betfair")
MIN_MATCHES = 20          # both players need this many rated matches (same as market_check.py)
MAX_STALE_HOURS = 12      # ignore a pre-match price last traded longer ago than this
ACTIVE_DAYS = 730         # a name can only match a player who has played in the last 2 years
SAME_MATCH_DAYS = (-4, 16)  # a result counts as "this match" if its tournament started 4 days after
                            # to 16 days before the Betfair match (covers qualifying and two-week events)
MIN_LEVEL_FOR_TABLE = 30  # levels with fewer matches than this are lumped into "All levels" only
MIN_EDGE = 0.03

TOUR_LEVELS = {"Grand Slam", "Masters", "ATP tour", "Tour finals", "Davis Cup", "Olympics"}
ITF_LEVELS = {"ITF M15", "ITF M25", "ITF (pre-2019)"}

# Latest day each round is likely to be played, counted from the tournament's start date
# (the Monday). Deliberately on the LATE side: a result only counts for a Betfair match on a
# later day, so guessing late can only leave information out, never let the future leak in.
ROUND_DAY = {"Q1": 0, "Q2": 1, "Q3": 1, "Q4": 1, "R128": 2, "R64": 2, "R32": 3, "R16": 4,
             "QF": 5, "SF": 6, "F": 7, "BR": 7, "RR": 6, "ER": 4}
SLAM_ROUND_DAY = {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0, "R128": 2, "R64": 4, "R32": 6, "R16": 8,
                  "QF": 10, "SF": 12, "F": 14}


def normalise(name):
    """Same as price_match.py: ignore capitals, accents, hyphens and extra spaces."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return " ".join(re.sub(r"[-.'’]", " ", name).lower().split())


# ============================================================ 1. reading Betfair's file

def betfair_files(paths):
    """Every .tar (or loose .bz2 file) in the folder(s)/file(s) given."""
    found = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            found += sorted(glob.glob(os.path.join(p, "**", "*.tar"), recursive=True))
            found += sorted(glob.glob(os.path.join(p, "**", "*.bz2"), recursive=True))
        elif os.path.exists(p):
            found.append(p)
    return found


def stream_texts(path):
    """Yield (name, raw bytes) of every market file, straight from the .tar without unpacking it."""
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tar:
            for member in tar:
                if member.isfile():
                    yield member.name, tar.extractfile(member).read()
    else:
        with open(path, "rb") as f:
            yield path, f.read()


def read_market(raw):
    """
    One Betfair market file -> dict, or (None, reason) if it's not a usable match odds market.

    The file is one JSON message per line. A message can carry the market's
    details ("marketDefinition": type, runners, in-play flag, result) and/or
    new last traded prices ("rc": [{"id": runner, "ltp": price}]). "pt" is the
    time of the message in milliseconds.
    """
    if raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    first = raw[:20000]
    if b'"MATCH_ODDS"' not in first:
        return None, "other market type"
    md_last, off_ms, market_time = None, None, None
    last_price = {}   # runner id -> (time, price), only prices before the off
    for line in raw.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        pt = msg.get("pt", 0)
        for mc in msg.get("mc", []):
            md = mc.get("marketDefinition")
            if md:
                if md.get("marketType") != "MATCH_ODDS":
                    return None, "other market type"
                md_last = md
                market_time = md.get("marketTime", market_time)
                if md.get("inPlay") and off_ms is None:
                    off_ms = pt
            if off_ms is None:
                for rc in mc.get("rc", []):
                    if "ltp" in rc:
                        last_price[rc["id"]] = (pt, rc["ltp"])
    if md_last is None:
        return None, "no market details"
    runners = md_last.get("runners", [])
    if len(runners) != 2:
        return None, "not two runners"
    if any("/" in str(r.get("name", "")) for r in runners):
        return None, "doubles"
    status = [r.get("status") for r in runners]
    if sorted(status) != ["LOSER", "WINNER"]:
        return None, "no winner (void or unsettled)"
    start = pd.Timestamp(market_time) if market_time else None
    if start is not None and start.tzinfo is not None:
        start = start.tz_convert(None)  # Betfair times are UTC
    if off_ms is None:  # never turned in-play: use the scheduled start
        if start is None:
            return None, "no start time"
        off_ms = start.value // 10**6
    off = pd.Timestamp(off_ms, unit="ms")
    prices = [last_price.get(r["id"]) for r in runners]
    if any(p is None for p in prices):
        return None, "no price before the start"
    if any((off_ms - p[0]) > MAX_STALE_HOURS * 3600_000 for p in prices):
        return None, "price before the start too old"
    (_, ltp_a), (_, ltp_b) = prices
    if ltp_a <= 1 or ltp_b <= 1:
        return None, "odd price"
    inv_a, inv_b = 1 / ltp_a, 1 / ltp_b
    return {
        "market_id": md_last.get("id") or "",
        "event": md_last.get("eventName", ""),
        "off": off,
        "day": off.normalize(),
        "name_a": runners[0]["name"], "name_b": runners[1]["name"],
        "ltp_a": ltp_a, "ltp_b": ltp_b,
        "p_bf_a": inv_a / (inv_a + inv_b),
        "a_won": status[0] == "WINNER",
        "commission": float(md_last.get("marketBaseRate", 5.0)) / 100,
    }, None


def load_betfair(paths):
    files = betfair_files(paths)
    if not files:
        raise SystemExit(f"No Betfair files found in {', '.join(paths)}.\n"
                         f"Put the .tar you downloaded into {BETFAIR_DIR} (see the top of this file).")
    rows, skipped, n = [], {}, 0
    for path in files:
        print(f"Reading {os.path.relpath(path, HERE) if path.startswith(HERE) else path} ...")
        for name, raw in stream_texts(path):
            n += 1
            try:
                row, why = read_market(raw)
            except (OSError, ValueError, KeyError, TypeError) as e:
                row, why = None, f"unreadable ({e.__class__.__name__})"
            if row is None:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                if not row["market_id"]:
                    row["market_id"] = os.path.basename(name).replace(".bz2", "")
                rows.append(row)
            if n % 5000 == 0:
                print(f"  {n:,} files read, {len(rows):,} usable match odds markets so far")
    bf = pd.DataFrame(rows).drop_duplicates("market_id")
    print(f"\nRead {n:,} market files. Usable singles match odds markets: {len(bf):,}")
    for why, c in sorted(skipped.items(), key=lambda x: -x[1]):
        print(f"  skipped {c:6,}  {why}")
    if bf.empty:
        raise SystemExit("No usable markets. Is this the tennis BASIC data?")
    print(f"Matches from {bf['day'].min():%d %b %Y} to {bf['day'].max():%d %b %Y}")
    return bf.sort_values("off").reset_index(drop=True)


# ============================================================ 2. finding players by name

class NameFinder:
    """Betfair name -> player id in the results data, or None. Never guesses between two people."""

    def __init__(self, df):
        side = []
        for s in ("winner", "loser"):
            part = df[[f"{s}_id", f"{s}_name", "date", "level"]].copy()
            part.columns = ["id", "name", "date", "level"]
            side.append(part)
        apps = pd.concat(side, ignore_index=True)
        apps["id"] = apps["id"].astype(int)
        apps = apps.sort_values("date")
        info = apps.groupby("id").agg(name=("name", "last"), last=("date", "max"))
        self.info = info
        self.by_full, self.by_tokens, self.by_initial = {}, {}, {}
        # Every spelling a player has had counts (names get corrected over the years).
        for pid, name in apps.drop_duplicates(["id", "name"])[["id", "name"]].itertuples(index=False):
            norm = normalise(name)
            toks = norm.split()
            self.by_full.setdefault(norm, set()).add(pid)
            self.by_tokens.setdefault(tuple(sorted(toks)), set()).add(pid)
            for i in range(1, len(toks)):  # "a de minaur", "a minaur", "de minaur a"
                surname = " ".join(toks[i:])
                self.by_initial.setdefault((toks[0][0], surname), set()).add(pid)
        self.all_norms = list(self.by_full)
        self.cache = {}

    def _active(self, ids, when):
        return {i for i in ids if (when - self.info.at[i, "last"]).days <= ACTIVE_DAYS}

    def find(self, name, when):
        """(id or None, how)."""
        key = (normalise(name), when.year, when.month)
        if key in self.cache:
            return self.cache[key]
        norm = key[0]
        toks = norm.split()
        result = (None, "not found")
        steps = [("exact name", self.by_full.get(norm, set())),
                 ("same words, other order", self.by_tokens.get(tuple(sorted(toks)), set()))]
        if len(toks) >= 2:
            # Betfair sometimes writes "A De Minaur" or "De Minaur A".
            if len(toks[0]) == 1:
                steps.append(("initial + surname", self.by_initial.get((toks[0], " ".join(toks[1:])), set())))
            if len(toks[-1]) == 1:
                steps.append(("surname + initial", self.by_initial.get((toks[-1], " ".join(toks[:-1])), set())))
        for how, ids in steps:
            ids = self._active(ids, when)
            if len(ids) == 1:
                result = (next(iter(ids)), how)
                break
            if len(ids) > 1:
                result = (None, "two or more players with this name")
                break
        if result[0] is None and result[1] == "not found":
            # Small spelling differences ("Aleksandr" v "Alexander"): one clear, close, active match only.
            close = difflib.get_close_matches(norm, self.all_norms, n=3, cutoff=0.88)
            ids = set()
            for c in close:
                if c.split()[-1][:3] == toks[-1][:3] or c.split()[0][:3] == toks[0][:3]:
                    ids |= self._active(self.by_full[c], when)
            if len(ids) == 1:
                result = (next(iter(ids)), "close spelling")
        self.cache[key] = result
        return result


def similar(a, b):
    a, b = normalise(a), normalise(b)
    words = {w for w in a.split() if len(w) >= 3} & {w for w in b.split() if len(w) >= 3}
    return 1.0 if words else difflib.SequenceMatcher(None, a, b).ratio()


def match_names(bf, df):
    finder = NameFinder(df)
    ids, hows = {"a": [], "b": []}, {"a": [], "b": []}
    for r in bf.itertuples():
        for s in ("a", "b"):
            pid, how = finder.find(getattr(r, f"name_{s}"), r.day)
            ids[s].append(pid)
            hows[s].append(how)
    bf["id_a"], bf["id_b"] = ids["a"], ids["b"]
    bf["how_a"], bf["how_b"] = hows["a"], hows["b"]

    # Second chance: one player found, and the results data shows him playing someone that week
    # whose name is close to the other Betfair name. That's almost certainly the opponent.
    games = results_by_player(df)
    rescued = 0
    for i, r in bf.iterrows():
        for known, missing in (("a", "b"), ("b", "a")):
            if pd.notna(r[f"id_{known}"]) and pd.isna(r[f"id_{missing}"]):
                cands = {(opp, name) for (d, opp, name, *_rest) in games.get(int(r[f"id_{known}"]), [])
                         if SAME_MATCH_DAYS[0] <= (r["day"] - d).days <= SAME_MATCH_DAYS[1]}
                good = [(opp, name) for opp, name in cands if similar(name, r[f"name_{missing}"]) >= 0.6]
                if len({o for o, _ in good}) == 1:
                    bf.at[i, f"id_{missing}"] = good[0][0]
                    bf.at[i, f"how_{missing}"] = "opponent in results that week"
                    rescued += 1
    finder.rescued = rescued
    return bf, finder


def results_by_player(df):
    """player id -> list of (tournament date, opponent id, opponent name, won?, level, surface, est date, court speed)."""
    out = {}
    for r in df[["date", "winner_id", "loser_id", "winner_name", "loser_name", "level", "surface",
                 "est_date", "court_speed"]].itertuples(index=False):
        w, l = int(r.winner_id), int(r.loser_id)
        out.setdefault(w, []).append((r.date, l, r.loser_name, True, r.level, r.surface, r.est_date,
                                      r.court_speed))
        out.setdefault(l, []).append((r.date, w, r.winner_name, False, r.level, r.surface, r.est_date,
                                      r.court_speed))
    return out


# ============================================================ 3. level, surface and the honest price

def estimated_day(df):
    """The latest day each result was probably played (see ROUND_DAY)."""
    slam = df["tourney_level"].astype(str).eq("G")
    days = np.where(slam, df["round"].map(SLAM_ROUND_DAY).fillna(14), df["round"].map(ROUND_DAY).fillna(7))
    return df["date"] + pd.to_timedelta(days, unit="D")


def label_levels(bf, df):
    """Level and surface of each Betfair match, from the results data where possible."""
    games = results_by_player(df)
    level, surface, data_winner, speed = [], [], [], []
    for r in bf.itertuples():
        lv, sf, dw, sp = None, "Hard", None, TYPICAL_SPEED["Hard"]
        if pd.notna(r.id_a) and pd.notna(r.id_b):
            a, b = int(r.id_a), int(r.id_b)
            for d, opp, _, won, lev, srf, _est, spd in games.get(a, []):
                if opp == b and SAME_MATCH_DAYS[0] <= (r.day - d).days <= SAME_MATCH_DAYS[1]:
                    lv, sf, dw, sp = lev, srf, ("A" if won else "B"), spd
            if lv is None:
                recent = []
                for pid in (a, b):
                    before = [g for g in games.get(pid, []) if g[6] < r.day]
                    recent.append(max(before, key=lambda g: g[6])[4] if before else None)
                lv = "ITF (probably)" if any(v in ITF_LEVELS for v in recent) else "Other (not in results data)"
        if lv in TOUR_LEVELS:
            lv = "ATP tour"
        level.append(lv)
        surface.append(sf)
        data_winner.append(dw)
        speed.append(sp)
    bf["level"], bf["surface"], bf["data_winner"] = level, surface, data_winner
    bf["court_speed"] = speed  # known before the tournament began; a typical hard court if unknown
    return bf


def price_with_model(bf, df, params):
    """
    The model's chance for player A in every Betfair match, using only results from
    before that match's day (and never the match itself).

    How: the results are run through the Elo model in order of the day they were
    (probably) played. Just before the first result dated on or after a Betfair
    match's day, the ratings are read off for that match. If the stream reaches the
    match itself first (it can happen when our date guess is early), the ratings are
    read off right there, before the match is used.
    """
    from elo_model import Player
    q = bf[bf["id_a"].notna() & bf["id_b"].notna()].sort_values("day")
    qi = list(q.index)
    days = q["day"].tolist()
    pair_of = {i: frozenset((int(bf.at[i, "id_a"]), int(bf.at[i, "id_b"]))) for i in qi}
    by_pair = {}
    for i in qi:
        by_pair.setdefault(pair_of[i], []).append(i)
    done = set()
    out = {}
    w = params["surface_weight"]
    blank = Player("?")
    state = {"next": 0}

    def answer(i, players):
        if i in done:
            return
        done.add(i)
        r = bf.loc[i]
        a, b = players.get(int(r.id_a), blank), players.get(int(r.id_b), blank)
        s = r.surface
        age_a, age_b = a.age_on(r.day), b.age_on(r.day)
        h2h_sum, h2h_n, _ = a.h2h.get(int(r.id_b), [0.0, 0, 0])
        ace_a, ret_a = a.serve_profile()
        ace_b, ret_b = b.serve_profile()
        nan = float("nan")
        adj = float(rule_adjustment(params, a.form_score(), b.form_score(), h2h_sum, h2h_n, 0.0, 0.0,
                                    nan if age_a is None else age_a, nan if age_b is None else age_b,
                                    a.hand, b.hand, ace_a, ret_a, ace_b, ret_b, s,
                                    r.court_speed, a.speed_pref(r.court_speed), b.speed_pref(r.court_speed)))
        out[i] = (win_probability(a.blended(s, w) + adj, b.blended(s, w)), a.matches, b.matches,
                  a.last_date, b.last_date)

    def hook(m, players):
        if m is None:
            for i in qi:
                answer(i, players)
            return
        while state["next"] < len(qi) and days[state["next"]] <= m.est_date:
            answer(qi[state["next"]], players)
            state["next"] += 1
        for i in by_pair.get(frozenset((int(m.winner_id), int(m.loser_id))), ()):
            if abs((m.est_date - bf.at[i, "day"]).days) <= SAME_MATCH_DAYS[1]:
                answer(i, players)

    ordered = df.sort_values(["est_date", "date", "tourney_id", "round_order", "match_num"], kind="stable")
    run_elo(ordered, params, hook=hook)
    cols = ["p_model_a", "matches_a", "matches_b", "last_result_a", "last_result_b"]
    for k, c in enumerate(cols):
        bf[c] = [out[i][k] if i in out else np.nan for i in bf.index]
    return bf


# ============================================================ 4. the report

def show_names(bf, finder):
    print("\n" + "=" * 70)
    print("NAME MATCHING")
    print("=" * 70)
    both = bf["id_a"].notna() & bf["id_b"].notna()
    one = bf["id_a"].notna() ^ bf["id_b"].notna()
    none = bf["id_a"].isna() & bf["id_b"].isna()
    print(f"Both players found:     {both.sum():6,}")
    print(f"Only one player found:  {one.sum():6,}   (a spelling we couldn't match, or a new player)")
    print(f"Neither found:          {none.sum():6,}   (nearly all women's matches: not in the men's data)")
    men = both.sum() + one.sum()
    if men:
        print(f"MATCH RATE: {both.sum() / men:.0%} of matches where at least one player is known "
              f"(i.e. men's matches) were fully matched.")
    hows = pd.concat([bf.loc[both, "how_a"], bf.loc[both, "how_b"]]).value_counts()
    print("How names were matched: " + ", ".join(f"{k} {v:,}" for k, v in hows.items()))
    in_data = bf["data_winner"].notna()
    if in_data.any():
        agree = (bf.loc[in_data, "data_winner"] == np.where(bf.loc[in_data, "a_won"], "A", "B")).mean()
        print(f"Check: {in_data.sum():,} matched matches are also in the results data, and the winner agrees "
              f"in {agree:.1%} of them.")
        print("  (Should be about 99%+. Much lower would mean names are being matched to the wrong people.)")

    missing = pd.concat([bf.loc[one & bf["id_a"].isna(), "name_a"], bf.loc[one & bf["id_b"].isna(), "name_b"]])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    counts = missing.value_counts().rename_axis("betfair_name").reset_index(name="matches")
    counts["why"] = [finder.find(n, bf["day"].max())[1] for n in counts["betfair_name"]]
    counts.to_csv(os.path.join(OUTPUT_DIR, "betfair_unmatched_names.csv"), index=False)
    if len(counts):
        print("Most common men's names we couldn't find (all in outputs/betfair_unmatched_names.csv):")
        for r in counts.head(12).itertuples():
            print(f"    {r.betfair_name:30s} {r.matches:3d} matches  ({r.why})")


def loss_table(t):
    print("\n" + "=" * 70)
    print("MODEL v BETFAIR: log loss (lower is better)")
    print("=" * 70)
    print("Diff = model minus Betfair, in thousandths. Negative would mean the model beat Betfair.")
    print("The 95% range shows how much luck alone could move the diff with this many matches.\n")
    print(f"{'level':30s}{'matches':>8}{'Betfair':>9}{'model':>9}{'diff':>9}   95% range")
    groups = [(lv, t[t["level"] == lv]) for lv in t["level"].value_counts().index]
    groups = [g for g in groups if len(g[1]) >= MIN_LEVEL_FOR_TABLE] + [("All levels", t)]
    results = {}
    for name, g in groups:
        lb, lm = per_match_loss(g["p_bf"].to_numpy()), per_match_loss(g["p_model"].to_numpy())
        d = lm - lb
        lo, hi = bootstrap_interval(d)
        results[name] = (len(g), d.mean(), lo, hi)
        print(f"{name:30s}{len(g):>8,}{lb.mean():>9.4f}{lm.mean():>9.4f}{1000 * d.mean():>+9.1f}"
              f"   {1000 * lo:+.1f} to {1000 * hi:+.1f}")
    small = [lv for lv, g in t.groupby("level") if len(g) < MIN_LEVEL_FOR_TABLE]
    if small:
        print(f"(Too few matches for their own row, but counted in 'All levels': {', '.join(small)})")
    return results


def blend_test(t):
    """Weight picked on one half of the period, scored on the other half (and the other way round)."""
    print("\n" + "=" * 70)
    print("BLEND TEST: Betfair mixed with a bit of the model")
    print("=" * 70)
    split = t["day"].sort_values().iloc[len(t) // 2]
    half = np.where(t["day"] < split, 0, 1)
    print(f"First half: before {split:%d %b} ({(half == 0).sum():,} matches). "
          f"Second half: from {split:%d %b} ({(half == 1).sum():,} matches).")
    print("Numbers are log loss MINUS Betfair's, in thousandths. Negative = the mix beat Betfair.\n")
    verdicts = {}
    groups = [("All levels", t)] + [(lv, t[t["level"] == lv]) for lv in t["level"].value_counts().index
                                    if (t["level"] == lv).sum() >= 2 * MIN_LEVEL_FOR_TABLE]
    for name, g in groups:
        p_bf, p_m = g["p_bf"].to_numpy(), g["p_model"].to_numpy()
        h = half[t.index.get_indexer(g.index)]
        if min((h == 0).sum(), (h == 1).sum()) < 10:
            continue
        loss_bf = per_match_loss(p_bf)
        print(f"  {name}:")
        for method in ("linear", "log-odds"):
            loss = {wt: per_match_loss(blend(p_bf, p_m, wt, method)) for wt in BLEND_WEIGHTS}
            oos = np.empty(len(g))
            picks = []
            for k in (0, 1):
                best = min(BLEND_WEIGHTS, key=lambda wt: loss[wt][h != k].mean())
                oos[h == k] = loss[best][h == k]
                picks.append(best)
            d = oos - loss_bf
            lo, hi = bootstrap_interval(d)
            verdicts[(name, method)] = (d.mean(), lo, hi)
            print(f"    {method:>8} mix: model share picked {picks[1]:.0%} on 1st half / {picks[0]:.0%} on 2nd half"
                  f" -> {1000 * d.mean():+.2f} (95% range {1000 * lo:+.2f} to {1000 * hi:+.2f})")
    return verdicts


def pretend_bets(t):
    """Back whichever side the model rates > MIN_EDGE better than the pre-match price, after commission."""
    print("\n" + "=" * 70)
    print(f"PRETEND $1 BACK BETS at Betfair's last pre-match price, when model EV > {MIN_EDGE:.0%} after commission")
    print("=" * 70)
    print("(Optimistic: you couldn't always have got that exact price, and it's the price at the very end.)")
    for name, g in [("All levels", t)] + list(t.groupby("level")):
        stakes, profit = 0, 0.0
        for r in g.itertuples():
            for p, price, won in ((r.p_model_a, r.ltp_a, r.a_won), (1 - r.p_model_a, r.ltp_b, not r.a_won)):
                net_price = 1 + (price - 1) * (1 - r.commission)
                if p * net_price - 1 > MIN_EDGE:
                    stakes += 1
                    profit += (net_price - 1) if won else -1
        if stakes:
            print(f"  {name:30s} {stakes:5,} bets, profit ${profit:8,.2f}, ROI {profit / stakes:+.1%}")


def load_old_params():
    """Settings without points-won ratings, saved by evaluate.py (None if there aren't any)."""
    path = os.path.join(OUTPUT_DIR, "best_params_without_points.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return {**DEFAULT_PARAMS, **json.load(f)}


def old_v_new(t):
    """Same matches, same Betfair prices: did points-won ratings get closer to Betfair?"""
    print("\n" + "=" * 70)
    print("NEW MODEL (points won) v OLD MODEL (wins only), log loss")
    print("=" * 70)
    print("Change = new minus old, in thousandths. Negative = points won made the model better.\n")
    print(f"{'level':30s}{'matches':>8}{'Betfair':>9}{'old':>9}{'new':>9}{'change':>9}   95% range")
    groups = [(lv, t[t["level"] == lv]) for lv in t["level"].value_counts().index]
    groups = [g for g in groups if len(g[1]) >= MIN_LEVEL_FOR_TABLE] + [("All levels", t)]
    for name, g in groups:
        lb = per_match_loss(g["p_bf"].to_numpy())
        lo_, ln = per_match_loss(g["p_model_old"].to_numpy()), per_match_loss(g["p_model"].to_numpy())
        d = ln - lo_
        lo, hi = bootstrap_interval(d)
        print(f"{name:30s}{len(g):>8,}{lb.mean():>9.4f}{lo_.mean():>9.4f}{ln.mean():>9.4f}{1000 * d.mean():>+9.1f}"
              f"   {1000 * lo:+.1f} to {1000 * hi:+.1f}")
    print("A 95% range entirely below 0 means points won really helped on these matches.")


def verdict(losses, blends):
    print("\n" + "=" * 70)
    print("WHAT IT MEANS")
    print("=" * 70)
    for name, (n, mean, lo, hi) in losses.items():
        if hi < 0:
            msg = "the model BEAT Betfair by more than luck explains. Check for a bug before celebrating."
        elif lo > 0:
            msg = "Betfair is sharper than the model (by more than luck explains)."
        else:
            msg = "can't separate them: the difference is within what luck produces."
        print(f"  {name} ({n:,} matches): {msg}")
    print()
    for (name, method), (mean, lo, hi) in blends.items():
        if hi < 0:
            msg = "HELPS. Mixing in the model beat Betfair on the half it wasn't tuned on."
        elif lo > 0:
            msg = "HURTS. Adding the model made Betfair worse."
        else:
            msg = "CAN'T TELL."
        print(f"  Blend, {name}, {method}: {msg}")
    print("\n  Six weeks is a short sample: a 'can't tell' here is normal, not a failure.")
    print("  A blend that HELPS at Challenger or ITF level is the result worth chasing: it means the")
    print("  model knows something the Betfair price doesn't, so prices where it disagrees are worth a look.")
    print("  ITF results stop in June 2026, so the model's ITF ratings are stale. A poor ITF score is")
    print("  mostly that, until a source of recent ITF results is added.")


def main():
    paths = sys.argv[1:] or [BETFAIR_DIR]
    bf = load_betfair(paths)

    params = {**DEFAULT_PARAMS, **(load_params() or {})}
    df = load_matches()
    df["est_date"] = estimated_day(df)
    end = df["date"].max()
    if end < bf["day"].max() - pd.Timedelta(days=10):
        print(f"\nWARNING: the results data's newest tournament starts {end:%d %b %Y}, before the end of the "
              "Betfair data. Run update_results.py first, or later matches can't be checked properly.")

    bf, finder = match_names(bf, df)
    bf = label_levels(bf, df)
    show_names(bf, finder)

    print("\nPricing every matched match with the model as it stood that day (takes a minute or two)...")
    bf = price_with_model(bf, df, params)
    old_params = load_old_params() if params.get("margin_weight", 0) else None
    if old_params is not None:
        print("...and again with the old model (no points won), to compare the two...")
        bf["p_model_old_a"] = price_with_model(bf.copy(), df, old_params)["p_model_a"]

    t = bf[bf["p_model_a"].notna()].copy()
    experienced = (t["matches_a"] >= MIN_MATCHES) & (t["matches_b"] >= MIN_MATCHES)
    print(f"\n{len(t):,} matched matches; {experienced.sum():,} where both players have {MIN_MATCHES}+ rated "
          f"matches (the rest are left out, as in market_check.py).")
    t = t[experienced].copy()
    t["p_bf"] = np.where(t["a_won"], t["p_bf_a"], 1 - t["p_bf_a"])        # chance each gave the WINNER
    t["p_model"] = np.where(t["a_won"], t["p_model_a"], 1 - t["p_model_a"])
    t["p_bf"], t["p_model"] = clip(t["p_bf"]), clip(t["p_model"])
    if old_params is not None:
        t["p_model_old"] = clip(np.where(t["a_won"], t["p_model_old_a"], 1 - t["p_model_old_a"]))
    keep = ["off", "level", "surface", "name_a", "name_b", "ltp_a", "ltp_b", "p_bf_a", "p_model_a", "a_won",
            "matches_a", "matches_b", "last_result_a", "last_result_b", "how_a", "how_b", "market_id"]
    if old_params is not None:
        keep.insert(keep.index("p_model_a") + 1, "p_model_old_a")
    t[keep].to_csv(os.path.join(OUTPUT_DIR, "betfair_check.csv"), index=False)
    if len(t) < 50:
        raise SystemExit("Fewer than 50 usable matches: too few to say anything.")

    losses = loss_table(t)
    if old_params is not None:
        old_v_new(t)
    blends = blend_test(t)
    pretend_bets(t)
    verdict(losses, blends)
    print("\nSaved outputs/betfair_check.csv (every priced match) and outputs/betfair_unmatched_names.csv.")


if __name__ == "__main__":
    main()
