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

Honesty rule: every prediction is made BEFORE the match result is used, so
each one is a genuine out-of-sample forecast, the same as when you bet.
"""

import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUTPUT_DIR = os.path.join(HERE, "outputs")

START_RATING = 1500.0
DEFAULT_PARAMS = {
    "k_scale": 250.0,       # overall size of K (FiveThirtyEight used 250)
    "surface_weight": 0.5,  # 0 = ignore surface, 1 = surface rating only
}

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
            "winner_rank", "loser_rank"]
    df = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in files], ignore_index=True)

    df = df.dropna(subset=["winner_id", "loser_id", "surface"])
    df["score"] = df["score"].astype(str)
    df = df[~df["score"].str.contains("W/O|DEF|unfinished", case=False)]  # never played
    df["retired"] = df["score"].str.contains("RET", case=False)
    # Tidy surface names ("clay" -> "Clay"); carpet is rare and plays like fast indoor hard.
    df["surface"] = df["surface"].astype(str).str.capitalize().replace({"Carpet": "Hard"})
    df["level"] = df["tourney_level"].astype(str).map(LEVEL_NAMES).fillna("Other")
    df["date"] = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(4)

    # All matches in a tournament share its start date, so sort by round too.
    df = df.sort_values(["date", "tourney_id", "round_order", "match_num"]).reset_index(drop=True)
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

    def blended(self, surface, weight):
        return weight * self.surface.get(surface, START_RATING) + (1 - weight) * self.overall


def k_factor(k_scale, matches_played):
    return k_scale / (matches_played + 5) ** 0.4


def run_elo(df, params=None):
    """
    Go through every match in date order: predict first, then update.
    Returns (predictions table, dict of player_id -> Player).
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

    p_winner, n_winner, n_loser, rest_w, rest_l = [], [], [], [], []
    for m in df.itertuples(index=False):
        a, b = get(m.winner_id, m.winner_name), get(m.loser_id, m.loser_name)
        s = m.surface

        # (1) PREDICT using ratings from before this match.
        p_winner.append(win_probability(a.blended(s, w), b.blended(s, w)))
        n_winner.append(a.matches)
        n_loser.append(b.matches)
        # Days since each player's previous tournament (a simple fatigue/rust feature to explore).
        rest_w.append((m.date - a.last_date).days if a.last_date is not None else np.nan)
        rest_l.append((m.date - b.last_date).days if b.last_date is not None else np.nan)

        # (2) UPDATE (skipped for retirements).
        if not m.retired:
            p_ovr = win_probability(a.overall, b.overall)
            a_change = k_factor(p["k_scale"], a.matches) * (1 - p_ovr)
            b_change = k_factor(p["k_scale"], b.matches) * (1 - p_ovr)
            a.overall += a_change
            b.overall -= b_change

            ra, rb = a.surface.get(s, START_RATING), b.surface.get(s, START_RATING)
            p_srf = win_probability(ra, rb)
            a.surface[s] = ra + k_factor(p["k_scale"], a.surface_matches.get(s, 0)) * (1 - p_srf)
            b.surface[s] = rb - k_factor(p["k_scale"], b.surface_matches.get(s, 0)) * (1 - p_srf)

            for pl in (a, b):
                pl.matches += 1
                pl.surface_matches[s] = pl.surface_matches.get(s, 0) + 1
        for pl in (a, b):
            pl.last_date = m.date

    preds = df.copy()
    preds["p_winner"] = p_winner
    preds["winner_matches_before"] = n_winner
    preds["loser_matches_before"] = n_loser
    preds["winner_days_since_last_event"] = rest_w
    preds["loser_days_since_last_event"] = rest_l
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
