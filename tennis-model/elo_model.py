"""
STEP 2: A surface-aware Elo rating for every player.

What is Elo? (the idea behind chess ratings)
--------------------------------------------
Every player has one number, their rating. New players start at 1500.
Before a match we turn the rating GAP into a win probability:

    P(A beats B) = 1 / (1 + 10 ** ((rating_B - rating_A) / 400))

    gap   0 -> 50%      gap 100 -> 64%
    gap 200 -> 76%      gap 400 -> 91%

After the match the winner takes points from the loser. How many depends on
how SURPRISING the result was:

    change = K * (1 - predicted_probability_of_the_winner)

A 90% favourite who wins gains little (K x 0.10). A 10% underdog who wins
gains a lot (K x 0.90).

K (learning speed) shrinks as a player plays more matches. Early on we know
little, so each result moves the rating a lot; after 200 matches each result
is a small nudge. This is the formula FiveThirtyEight used for tennis:

    K = k_scale / (matches_played + 5) ** 0.4

Surface
-------
You know better than anyone that a clay-courter on a fast indoor hard court
is a different player. So every player has TWO ratings:
  * an overall rating (all matches), and
  * a rating for each surface (only matches on that surface).
The prediction blends them: surface_weight x surface + (1 - surface_weight) x overall.
evaluate.py tests which blend works best.

What we leave out
-----------------
Walkovers (match never played) are ignored completely. Retirements are
skipped for rating updates too, because "retired injured at 2-1 in the
first set" doesn't tell us who's better. (Bookies have different rules for
retirements, so check yours: see README.)

Points won (margin_weight)
--------------------------
Optionally, a win doesn't count as a flat 1: it counts by how dominant it was,
measured by the share of all POINTS each player won (or games, when a match
has no point stats). A 6-1 6-2 win teaches the model more than a 7-6 7-6 scrape.
See match_result() below. evaluate.py decides whether this is on.

Extra rules (all switchable, all OFF by default)
------------------------------------------------
These nudge the PREDICTION only. They never change the ratings themselves, so
switching one on or off can't break anything else. Each is a number of Elo
points; 0 means "off". evaluate.py tests whether each one earns its place.

  form_weight      FORM. For each of a player's last 10 matches we note how
                   much better or worse they did than the model expected
                   (won a match we gave them 30% for: +0.7; lost one we gave
                   them 80% for: -0.8). The average of those "surprises" is
                   their form. Rating nudge = form_weight x (form A - form B).
                   Note: Elo already rewards recent wins, so this only helps if
                   hot/cold streaks carry on MORE than Elo expects.
  h2h_weight       HEAD TO HEAD. The same "surprise" idea, but only for past
                   meetings of these two players: does A keep beating B more
                   than their ratings say? Rating nudge =
                   h2h_weight x (sum of A's surprises vs B) / (meetings + 2).
                   The "+ 2" stops one or two meetings counting for much.
  fatigue_penalty  TIRED FROM YESTERDAY. Points taken off a player whose
                   previous match was the round before in the SAME tournament
                   (best-of-3 events, where rounds are almost always on
                   consecutive days) and lasted 3 hours or more.
                   The data has no match dates, only the tournament's start
                   date, so "the round before in the same event" is our best
                   stand-in for "yesterday". Match length ("minutes") is only
                   recorded for ATP tour and Challenger matches, not ITF.
  fatigue_games_proxy  If True, when minutes are missing (ITF), a three-setter
                   with 34+ games counts as a "3-hour match". This is a rough
                   guess: only about 1 in 4 such matches really hit 3 hours.
  age_weight       AGE. Points taken off per year older than the opponent.
                   Elo is slow to notice that young players are still
                   improving and older players are fading: in this data
                   teenagers win about 3 points more often than Elo expects
                   and over-35s about 5 points less.
  lefty_weight     LEFTY v RIGHTY. Points for a left-hander facing a
                   right-hander (from the "hand" column, known at every level).
  serve_matchup_weight  BIG SERVER v POOR RETURNER. Uses each player's last 30
                   matches with stats (ATP tour and Challenger; ITF mostly has
                   none). Bonus = how far A's ace rate is above average x how
                   far B's return points won is below average (both only
                   counted when "above"/"below"), minus the same the other
                   way round. Elo already knows who is better overall; this
                   asks whether this particular style clash adds anything.
  grass_serve_weight  BIG SERVER ON GRASS (20 unless court speed replaces it). On grass only,
                   points per standard deviation (about 3.3 percentage points)
                   of ace-rate edge over the opponent. Ace rate = last 30
                   matches with stats. On grass, the clearly bigger server won
                   about 59% when Elo expected 54%, in 2021-23 and again in
                   2024-26. Never touches clay or hard-court matches.

  ace_speed_weight  BIG SERVER x COURT SPEED. Points per standard deviation of ace-rate
                   edge, multiplied by how fast the court is (court_speed.py; log scale,
                   0 = average court). So the bigger server gains points on fast courts
                   and LOSES some on slow ones. When this is on it replaces the grass
                   rule above, because grass is just one kind of fast court.
  speed_pref_weight  LIKES IT FAST OR SLOW. For each player we fit a line through his
                   past matches: does he beat expectations by more as courts get faster?
                   (Pulled strongly toward "no preference" until he has plenty of
                   matches at different speeds.) The rule moves the price by that line.

Honesty rule: every prediction is made BEFORE the match result is used, so
each one is a genuine out-of-sample forecast, the same as when you bet.
"""

import glob
import os
import re
from collections import deque

import numpy as np
import pandas as pd

from court_speed import court_speeds

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUTPUT_DIR = os.path.join(HERE, "outputs")

START_RATING = 1500.0
DEFAULT_PARAMS = {
    "k_scale": 250.0,       # overall size of K (FiveThirtyEight used 250)
    "surface_weight": 0.5,  # 0 = ignore surface, 1 = surface rating only
    # Extra rules: 0 / False = off. See the top of this file.
    "form_weight": 0.0,
    "h2h_weight": 0.0,
    "fatigue_penalty": 0.0,
    "fatigue_games_proxy": False,
    "age_weight": 0.0,
    "lefty_weight": 0.0,
    "serve_matchup_weight": 0.0,
    "grass_serve_weight": 20.0,  # on until evaluate.py replaces it with court speed (see top)
    "ace_speed_weight": 0.0,     # court speed rules: evaluate.py switches them on (and grass off)
    "speed_pref_weight": 0.0,
    # Points-won ratings (changes the RATINGS themselves, see match_result). 0 = off.
    "margin_weight": 0.0,
    "margin_source": "points",   # "points" (games when point stats are missing) or "games" only
}
FORM_WINDOW = 10        # "form" = the last 10 matches
H2H_SHRINK = 2          # head-to-head is divided by (meetings + 2)
LONG_MATCH_MINUTES = 180
PROXY_MIN_GAMES = 34
AGE_MIN, AGE_MAX = 18, 38  # ages outside this range count as 18 or 38
# Points-won ratings: how many Elo points one percentage point of share is "worth".
# Picked on the 2021-2023 tuning years (evaluate.py never tunes on 2024+). For scale:
# on average a player 100 Elo points better wins about 1.8% more of the points, but
# Elo gaps are themselves fuzzy, so the real link is steeper than that average.
ELO_PER_POINT_SHARE = 11000.0  # winning 1% more of the points ~ playing 110 Elo points better
ELO_PER_GAME_SHARE = 5000.0    # winning 1% more of the games ~ playing 50 Elo points better
SERVE_WINDOW = 30          # serve/return stats: a player's last 30 matches that have stats
SERVE_MIN_MATCHES = 10     # ...and at least 10 of them, or the matchup rule stays silent
# Spread of players' 30-match averages, measured on 2015-2020 only (so the test years can't leak in).
ACE_AVG, ACE_SD = 0.063, 0.033       # aces per serve point
RET_AVG, RET_SD = 0.382, 0.028       # share of return points won

# Court speed. Used when a match's court isn't known: a typical court on that surface (log scale, 2015-2020).
TYPICAL_SPEED = {"Hard": 0.12, "Clay": -0.29, "Grass": 0.23}
SPEED_PREF_SHRINK = 20.0   # how strongly a player's speed preference is pulled toward "none"

LEVEL_NAMES = {"G": "Grand Slam", "M": "Masters", "A": "ATP tour", "F": "Tour finals",
               "D": "Davis Cup", "O": "Olympics", "C": "Challenger",
               "15": "ITF M15", "25": "ITF M25", "S": "ITF (pre-2019)"}
ROUND_ORDER = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "RR": 4, "R128": 5, "R64": 6, "R32": 7,
               "R16": 8, "QF": 9, "SF": 10, "BR": 11, "F": 12, "ER": 4}


def win_probability(rating_a, rating_b):
    """Elo formula: chance player A beats player B."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def load_matches(data_dir=DATA_DIR):
    """Read every downloaded CSV into one table, in the order matches were played."""
    files = sorted(glob.glob(os.path.join(data_dir, "atp_matches_*.csv")))
    if not files:
        raise SystemExit(f"No data in {data_dir}. Run download_data.py first.")
    cols = ["tourney_id", "tourney_name", "surface", "tourney_level", "tourney_date", "match_num",
            "round", "best_of", "score", "winner_id", "winner_name", "loser_id", "loser_name",
            "winner_rank", "loser_rank", "minutes", "winner_age", "loser_age", "winner_hand", "loser_hand",
            "w_ace", "w_svpt", "w_1stWon", "w_2ndWon", "l_ace", "l_svpt", "l_1stWon", "l_2ndWon"]
    df = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in files], ignore_index=True)

    df = df.dropna(subset=["winner_id", "loser_id", "surface"])
    df["score"] = df["score"].fillna("").astype(str)
    df = df[~df["score"].str.contains("W/O|DEF|unfinished", case=False)]  # never played
    df["retired"] = df["score"].str.contains("RET", case=False)
    # Tidy surface names ("clay" -> "Clay"); carpet is rare and plays like fast indoor hard.
    df["surface"] = df["surface"].astype(str).str.capitalize().replace({"Carpet": "Hard"})
    df["level"] = df["tourney_level"].astype(str).map(LEVEL_NAMES).fillna("Other")
    df["date"] = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(4)
    # Was this a long match? "long" uses the real length (3h+); "long_proxy" also
    # counts three-setters with 34+ games when the length wasn't recorded (ITF).
    games = df["score"].map(lambda sc: sum(int(x) + int(y) for x, y in re.findall(r"(\d+)-(\d+)", sc)))
    sets = df["score"].str.count(r"\d+-\d+")
    df["long"] = df["minutes"] >= LONG_MATCH_MINUTES
    # Margin of victory, from the winner's side: share of all games won (from the score,
    # known for almost every match) and share of all points won (needs serve stats).
    lost = df["score"].map(lambda sc: sum(int(y) for _, y in re.findall(r"(\d+)-(\d+)", sc)))
    df["games_share"] = ((games - lost) / games.where(games > 0)).astype(float)
    w_pts = df["w_1stWon"] + df["w_2ndWon"] + df["l_svpt"] - df["l_1stWon"] - df["l_2ndWon"]
    has_pts = (df["w_svpt"] > 20) & (df["l_svpt"] > 20)
    df["points_share"] = (w_pts / (df["w_svpt"] + df["l_svpt"])).where(has_pts)
    df["long_proxy"] = df["long"] | (df["minutes"].isna() & (sets >= 3) & (games >= PROXY_MIN_GAMES))

    # All matches in a tournament share its start date, so sort by round too.
    df = df.sort_values(["date", "tourney_id", "round_order", "match_num"]).reset_index(drop=True)
    df["court_speed"] = court_speeds(df)[0]  # how fast this court was, from EARLIER tournaments only
    print(f"Loaded {len(df):,} matches from {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
    return df


class Player:
    """Everything we track about one player."""
    def __init__(self, name):
        self.name = name
        self.overall = START_RATING
        self.surface = {}          # surface -> rating
        self.matches = 0
        self.surface_matches = {}  # surface -> number of matches
        self.last_date = None
        self.form = deque(maxlen=FORM_WINDOW)  # recent "surprises" (actual - expected)
        self.h2h = {}              # opponent id -> [sum of surprises vs them, meetings, wins]
        self.serve = deque(maxlen=SERVE_WINDOW)  # (aces, serve points, return points, return points won)
        self.speed_fit = [0.0, 0.0, 0.0, 0]  # sums for the speed-preference line (see add_speed_result)
        self.last_match = None     # (tourney_id, was it long?, was it long by proxy?)
        self.age_seen = None       # (date, age on that date): used to work out age today
        self.hand = "U"            # L, R or U (unknown)

    def serve_profile(self):
        """(ace rate, share of return points won) over recent matches with stats, or NaNs."""
        if len(self.serve) < SERVE_MIN_MATCHES:
            return np.nan, np.nan
        aces, svpt, rpt, rwon = (sum(x) for x in zip(*self.serve))
        return aces / svpt, rwon / rpt

    def speed_pref(self, speed):
        """Elo points this player gains (or loses) on a court this fast, compared with his usual courts."""
        sxy, sxx, total, n = self.speed_fit
        if n == 0 or speed != speed:
            return 0.0
        return 400 * sxy / (sxx + SPEED_PREF_SHRINK) * (speed - total / n)

    def add_speed_result(self, speed, surprise):
        """Update the line: surprise (result minus expected) against court speed."""
        if speed != speed:
            return
        f = self.speed_fit
        f[2] += speed
        f[3] += 1
        away = speed - f[2] / f[3]
        f[0] += surprise * away
        f[1] += away * away

    def form_score(self):
        return sum(self.form) / len(self.form) if self.form else 0.0

    def age_on(self, when):
        if self.age_seen is None:
            return None
        date, age = self.age_seen
        return age + (pd.Timestamp(when) - date).days / 365.25

    def blended(self, surface, weight):
        return weight * self.surface.get(surface, START_RATING) + (1 - weight) * self.overall


def serve_clash(ace_a, ret_b):
    """How much A is a big server facing a poor returner (0 if not, or stats unknown)."""
    big = np.maximum(0, (np.asarray(ace_a, float) - ACE_AVG) / ACE_SD)
    poor = np.maximum(0, (RET_AVG - np.asarray(ret_b, float)) / RET_SD)
    return np.nan_to_num(big * poor)


def rule_adjustment(p, form_a, form_b, h2h_sum, h2h_n, tired_a, tired_b, age_a, age_b,
                    hand_a="U", hand_b="U", ace_a=np.nan, ret_a=np.nan, ace_b=np.nan, ret_b=np.nan,
                    surface=None, court_speed=np.nan, pref_a=0.0, pref_b=0.0):
    """Extra Elo points for player A from the switchable rules (0 if all are off)."""
    # Big server on grass: ace-rate edge in standard deviations, grass only, unknown stats -> 0.
    on_grass = np.asarray(surface) == "Grass"
    ace_edge = np.nan_to_num((np.asarray(ace_a, float) - np.asarray(ace_b, float)) / ACE_SD)
    age_gap = np.nan_to_num(np.clip(age_a, AGE_MIN, AGE_MAX) - np.clip(age_b, AGE_MIN, AGE_MAX))  # unknown age -> 0
    hand_a, hand_b = np.asarray(hand_a), np.asarray(hand_b)
    lefty = ((hand_a == "L") & (hand_b == "R")).astype(float) - ((hand_a == "R") & (hand_b == "L"))
    return (p.get("lefty_weight", 0.0) * lefty
            + p.get("serve_matchup_weight", 0.0) * (serve_clash(ace_a, ret_b) - serve_clash(ace_b, ret_a))
            + p.get("form_weight", 0.0) * (form_a - form_b)
            - p.get("age_weight", 0.0) * age_gap
            + p.get("h2h_weight", 0.0) * h2h_sum / (h2h_n + H2H_SHRINK)
            - p.get("fatigue_penalty", 0.0) * (tired_a - tired_b)
            + p.get("grass_serve_weight", 0.0) * ace_edge * on_grass
            + p.get("ace_speed_weight", 0.0) * ace_edge * np.nan_to_num(court_speed)  # unknown court -> 0
            + p.get("speed_pref_weight", 0.0) * (pref_a - pref_b))


def apply_rules(preds, params):
    """Re-score a predictions table with different rule settings, without re-running Elo.
    (Possible because the rules only nudge predictions; they never change ratings.)"""
    proxy = params.get("fatigue_games_proxy", False)
    tw = preds["winner_tired_proxy" if proxy else "winner_tired"].astype(float)
    tl = preds["loser_tired_proxy" if proxy else "loser_tired"].astype(float)
    adj = rule_adjustment(params, preds["winner_form"], preds["loser_form"],
                          preds["h2h_surprise"], preds["h2h_meetings"], tw, tl,
                          preds["winner_age"], preds["loser_age"], preds["winner_hand"], preds["loser_hand"],
                          preds["winner_ace_rate"], preds["winner_return_won"],
                          preds["loser_ace_rate"], preds["loser_return_won"], preds["surface"],
                          preds["court_speed"], preds["winner_speed_pref"], preds["loser_speed_pref"])
    return 1.0 / (1.0 + 10 ** (-(preds["elo_gap"] + adj) / 400.0))


def is_tired(player, tourney_id, best_of, proxy):
    """Previous match was the round before in this same best-of-3 event, and it was long."""
    lm = player.last_match
    if lm is None or lm[0] != tourney_id or best_of != 3:
        return False
    return lm[2] if proxy else lm[1]


def match_result(m, p):
    """
    POINTS-WON RATINGS. The "result" Elo learns from, from the winner's side.
    Plain Elo uses 1: a win is a win, whether it was 6-0 6-0 or a lucky 7-6 7-6.
    With margin_weight above 0, the result also says HOW the match went: the share
    of all points the winner won is turned into the win chance that level of play
    usually goes with (games won when a match has no point stats, e.g. most ITF
    matches before 2025):

        winner won 50.5% of the points -> counts like 0.58 (a coin-flip match)
        winner won 52%                 -> 0.78
        winner won 55%                 -> 0.96 (a thrashing)
        winner won FEWER points (49%)  -> 0.37: his rating can drop despite the win

        result = (1 - margin_weight) x 1 + margin_weight x (that win chance)

    Why it helps: who won a single match is a noisy coin toss, but 150-odd points
    are a much bigger sample of how well each player actually played. Elo then
    moves the ratings by K x (result - expected), exactly as before.
    """
    weight = p.get("margin_weight", 0.0)
    if not weight:
        return 1.0
    share, per = m.points_share, ELO_PER_POINT_SHARE
    if p.get("margin_source", "points") == "games" or share != share:  # no point stats -> games
        share, per = m.games_share, ELO_PER_GAME_SHARE
    if share != share:  # no usable score either: a plain win
        return 1.0
    margin = 1.0 / (1.0 + 10 ** (-(share - 0.5) * per / 400.0))
    return (1 - weight) + weight * margin


def k_factor(k_scale, matches_played):
    return k_scale / (matches_played + 5) ** 0.4


def run_elo(df, params=None, hook=None):
    """
    Go through every match in date order: predict first, then update.
    Returns (predictions table, dict of player_id -> Player).

    hook (optional): a function called as hook(match, players) just BEFORE each
    match is used, and once more as hook(None, players) at the end. betfair_check.py
    uses it to read the ratings at any moment in time without peeking ahead.
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    w = p["surface_weight"]
    players = {}

    def get(pid, name):
        if pid not in players:
            players[pid] = Player(name)
        players[pid].name = name  # keep the latest spelling
        return players[pid]

    cols = {c: [] for c in ("elo_gap", "winner_matches_before", "loser_matches_before",
                            "winner_days_since_last_event", "loser_days_since_last_event",
                            "winner_form", "loser_form", "h2h_surprise", "h2h_meetings",
                            "winner_tired", "loser_tired", "winner_tired_proxy", "loser_tired_proxy",
                            "h2h_wins", "winner_ace_rate", "winner_return_won",
                            "loser_ace_rate", "loser_return_won", "winner_speed_pref", "loser_speed_pref")}
    for m in df.itertuples(index=False):
        if hook is not None:
            hook(m, players)
        a, b = get(m.winner_id, m.winner_name), get(m.loser_id, m.loser_name)
        s = m.surface

        # (1) PREDICT using ratings from before this match.
        p_base = win_probability(a.blended(s, w), b.blended(s, w))
        h2h = a.h2h.get(m.loser_id, [0.0, 0, 0])
        cols["elo_gap"].append(a.blended(s, w) - b.blended(s, w))
        cols["winner_matches_before"].append(a.matches)
        cols["loser_matches_before"].append(b.matches)
        # Days since each player's previous tournament (a simple fatigue/rust feature to explore).
        cols["winner_days_since_last_event"].append((m.date - a.last_date).days if a.last_date is not None else np.nan)
        cols["loser_days_since_last_event"].append((m.date - b.last_date).days if b.last_date is not None else np.nan)
        cols["winner_form"].append(a.form_score())
        cols["loser_form"].append(b.form_score())
        cols["h2h_surprise"].append(h2h[0])
        cols["h2h_meetings"].append(h2h[1])
        cols["h2h_wins"].append(h2h[2])
        for who, pl in (("winner", a), ("loser", b)):
            ace, ret = pl.serve_profile()
            cols[f"{who}_ace_rate"].append(ace)
            cols[f"{who}_return_won"].append(ret)
            cols[f"{who}_speed_pref"].append(pl.speed_pref(m.court_speed))
        for who, pl in (("winner", a), ("loser", b)):
            cols[f"{who}_tired"].append(is_tired(pl, m.tourney_id, m.best_of, proxy=False))
            cols[f"{who}_tired_proxy"].append(is_tired(pl, m.tourney_id, m.best_of, proxy=True))

        # (2) UPDATE (skipped for retirements).
        if not m.retired:
            result = match_result(m, p)  # 1 for a plain win; less for a narrow one (see match_result)
            p_ovr = win_probability(a.overall, b.overall)
            a_change = k_factor(p["k_scale"], a.matches) * (result - p_ovr)
            b_change = k_factor(p["k_scale"], b.matches) * (result - p_ovr)
            a.overall += a_change
            b.overall -= b_change

            ra, rb = a.surface.get(s, START_RATING), b.surface.get(s, START_RATING)
            p_srf = win_probability(ra, rb)
            a.surface[s] = ra + k_factor(p["k_scale"], a.surface_matches.get(s, 0)) * (result - p_srf)
            b.surface[s] = rb - k_factor(p["k_scale"], b.surface_matches.get(s, 0)) * (result - p_srf)

            for pl in (a, b):
                pl.matches += 1
                pl.surface_matches[s] = pl.surface_matches.get(s, 0) + 1
            a.add_speed_result(m.court_speed, result - p_base)
            b.add_speed_result(m.court_speed, p_base - result)
            # Form and head-to-head remember how surprising this result was.
            surprise = 1 - p_base
            a.form.append(surprise)
            b.form.append(-surprise)
            a.h2h.setdefault(m.loser_id, [0.0, 0, 0])
            b.h2h.setdefault(m.winner_id, [0.0, 0, 0])
            a.h2h[m.loser_id][2] += 1
            a.h2h[m.loser_id][0] += surprise
            b.h2h[m.winner_id][0] -= surprise
            a.h2h[m.loser_id][1] += 1
            b.h2h[m.winner_id][1] += 1
        # Serve/return stats from this match go into each player's recent profile.
        if m.w_svpt > 20 and m.l_svpt > 20 and m.w_ace == m.w_ace and m.l_ace == m.l_ace:  # stats present
            w_won, l_won = m.w_1stWon + m.w_2ndWon, m.l_1stWon + m.l_2ndWon
            a.serve.append((m.w_ace, m.w_svpt, m.l_svpt, m.l_svpt - l_won))
            b.serve.append((m.l_ace, m.l_svpt, m.w_svpt, m.w_svpt - w_won))
        for pl, hand in ((a, m.winner_hand), (b, m.loser_hand)):
            if hand in ("L", "R"):
                pl.hand = hand
        for pl, age in ((a, m.winner_age), (b, m.loser_age)):
            pl.last_date = m.date
            pl.last_match = (m.tourney_id, bool(m.long), bool(m.long_proxy))
            if age == age:  # not missing
                pl.age_seen = (m.date, float(age))

    if hook is not None:
        hook(None, players)
    preds = df.copy()
    for c, v in cols.items():
        preds[c] = v
    preds["p_elo"] = 1.0 / (1.0 + 10 ** (-preds["elo_gap"] / 400.0))  # plain Elo, no extra rules
    preds["p_winner"] = apply_rules(preds, p)                         # with any rules switched on
    return preds, players


def ratings_table(players, surface_weight=DEFAULT_PARAMS["surface_weight"]):
    rows = []
    for pid, pl in players.items():
        row = {"player_id": pid, "player": pl.name, "overall": round(pl.overall),
               "matches": pl.matches, "last_played": pl.last_date}
        for s in ("Hard", "Clay", "Grass"):
            row[s.lower()] = round(pl.blended(s, surface_weight))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("overall", ascending=False).reset_index(drop=True)


def load_params():
    import json
    path = os.path.join(OUTPUT_DIR, "best_params.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


if __name__ == "__main__":
    params = load_params()
    print(f"Settings: {params or DEFAULT_PARAMS}" + ("" if params else " (defaults: run evaluate.py to tune)"))
    df = load_matches()
    preds, players = run_elo(df, params)
    w = (params or DEFAULT_PARAMS)["surface_weight"]
    table = ratings_table(players, w)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    table.to_csv(os.path.join(OUTPUT_DIR, "ratings.csv"), index=False)
    preds.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False)

    active = table[table["last_played"] >= df["date"].max() - pd.Timedelta(days=90)]
    print("\nTop 25 active players (the 'hard'/'clay'/'grass' columns are the blended ratings used to predict):")
    print(active.head(25).drop(columns=["player_id"]).to_string(index=False))
    print("\nSaved outputs/ratings.csv (every player) and outputs/predictions.csv (every match).")
