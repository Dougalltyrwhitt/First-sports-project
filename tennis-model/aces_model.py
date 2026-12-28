"""
TOTAL ACES MODEL: how many aces will both players hit between them?

This is separate from the match-winner model. It borrows its ratings and court
speeds, but changes nothing in it.

How a prediction is built
-------------------------
1. SERVER. Each player has an ace rating: aces he hit / aces an average player
   would have hit in the same matches. 1.5 means 50% more than average.
2. RETURNER. Each player also has an "aces allowed" rating, the same idea for
   aces hit against him. Under 1 = gets a lot of serves back.
   Both ratings allow for the opponent and the court each time, count recent
   matches more, and start from "average" until a player has enough matches.
3. COURT. Surface plus the tournament's own speed (court_speed.py), and how many
   aces have been hit in EARLIER ROUNDS of this same event, which picks up this
   year's balls and conditions.
4. MATCH LENGTH. Best of 3 or 5, how close the match should be (Elo gap), and how
   well both players hold serve. Nobody knows the length in advance, so the model
   never uses the real one to predict.

Those go into one formula for the AVERAGE number of aces. Its weights are fitted
on past matches (2021-2023).

Why the average isn't enough
----------------------------
A bet on over 12.5 needs the CHANCE of 13 or more. Aces are very spread out: the
same two players can produce 6 one day and 20 the next, mostly because one match is
6-2 6-2 and the other is three tiebreaks. So the model also fits how wide the spread
is (a "negative binomial" distribution: a bell curve for counts, with a long tail on
the high side) and reads over/under chances from that.

Honesty rule: every number used for a match comes from earlier matches only.
Retired matches are not used to fit or score totals (they're cut short), but their
aces per serve point still teach us about the players.
"""

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import nbinom

from court_speed import AVG_ACE
from elo_model import run_elo

# Fixed ratings settings for "how close will it be", so this model doesn't shift
# whenever evaluate.py re-tunes the match-winner model.
ELO_PARAMS = {"k_scale": 300.0, "surface_weight": 0.25, "margin_weight": 1.0, "age_weight": 4.0}
AVG_HOLD = 0.62          # share of serve points won by a typical player
HOLD_PRIOR = 300.0       # serve points of "average player" mixed into that
SIMPLE_WINDOW = 20       # the simple baseline: each player's last 20 matches
FIT_START, FIT_END = "2021-01-01", "2024-01-01"   # formula weights are fitted on these years only
MIN_STATS = 10           # both players need this many matches with ace stats to be fitted or scored

# Levels where bookies are likely to offer aces and the stats are reliable.
LEVELS = {"ATP tour", "Masters", "Grand Slam", "Tour finals", "Challenger"}

# Picked on 2021-2023 by aces_evaluate.py --tune
SETTINGS = {
    "memory": 25,         # a match this many matches ago counts half as much as today's
    "prior": 10.0,        # expected aces of "average player" mixed into each rating
    "surface_prior": 80.0,  # same, for pulling a player's surface rating toward his overall one
    "event_prior": 30.0,  # same, for the aces in earlier rounds of this event
}


class Profiles(defaultdict):
    """player id -> AceProfile, plus events: (tourney_id, surface) -> [aces, expected aces]."""
    def __init__(self):
        super().__init__(AceProfile)
        self.events = defaultdict(lambda: [0.0, 0.0])


class AceProfile:
    """What we know about one player's serving and returning, from past matches."""
    __slots__ = ("aces", "exp", "allowed", "allowed_exp", "surf", "won", "pts", "n", "recent")

    def __init__(self):
        self.aces = self.exp = self.allowed = self.allowed_exp = 0.0
        self.surf = {}        # surface -> [aces, expected aces given his overall rating]
        self.won = self.pts = 0.0   # serve points won and played
        self.n = 0
        self.recent = []      # aces hit in recent completed best-of-3 matches (simple baseline only)

    def serve(self, prior):
        return (self.aces + prior) / (self.exp + prior)

    def allow(self, prior):
        return (self.allowed + prior) / (self.allowed_exp + prior)

    def on_surface(self, surface, prior):
        a, e = self.surf.get(surface, (0.0, 0.0))
        return (a + prior) / (e + prior)

    def hold(self):
        return (self.won + HOLD_PRIOR * AVG_HOLD) / (self.pts + HOLD_PRIOR)


def has_stats(df):
    return ((df["w_svpt"] > 20) & (df["l_svpt"] > 20) & df["w_ace"].notna() & df["l_ace"].notna()).to_numpy()


def ace_features(df, settings=None):
    """
    Walk through every match in order. Returns (one row of features per match, all known
    BEFORE it; players' profiles today, which also carry .events: aces and expected aces
    per tournament so far). df is load_matches() output (already in order).
    """
    st = {**SETTINGS, **(settings or {})}
    keep = 0.5 ** (1.0 / st["memory"])
    prior, sprior, eprior = st["prior"], st["surface_prior"], st["event_prior"]
    players = Profiles()
    event = players.events
    ok, out = has_stats(df), np.full((len(df), 6), np.nan)
    waiting, now = [], None     # matches in the round being played: not known to each other
    cols = ["winner_id", "loser_id", "tourney_id", "round", "surface", "court_speed", "best_of", "retired",
            "w_ace", "w_svpt", "l_ace", "l_svpt", "w_1stWon", "w_2ndWon", "l_1stWon", "l_2ndWon"]

    for i, m in enumerate(df[cols].itertuples(index=False)):
        if (m.tourney_id, m.round) != now:
            for key, aces, exp in waiting:
                event[key][0] += aces
                event[key][1] += exp
            waiting.clear()
            now = (m.tourney_id, m.round)
        a, b, s = players[m.winner_id], players[m.loser_id], m.surface
        sa, sb, la, lb = a.serve(prior), b.serve(prior), a.allow(prior), b.allow(prior)
        fa, fb = a.on_surface(s, sprior), b.on_surface(s, sprior)
        key = (m.tourney_id, s)
        ea, ee = event.get(key, (0.0, 0.0))
        out[i] = features_row(sa, sb, la, lb, fa, fb) + (
            math.log((ea + eprior) / (ee + eprior)), a.hold() + b.hold() - 2 * AVG_HOLD,
            simple_average(a, b), min(a.n, b.n))
        if not ok[i]:
            continue
        speed = math.exp(m.court_speed)
        base_a, base_b = AVG_ACE * m.w_svpt * speed, AVG_ACE * m.l_svpt * speed
        waiting.append((key, m.w_ace + m.l_ace, base_a * sa * fa * lb + base_b * sb * fb * la))
        for p, aces, base, s_own, l_opp, won, pts in (
                (a, m.w_ace, base_a, sa, lb, m.w_1stWon + m.w_2ndWon, m.w_svpt),
                (b, m.l_ace, base_b, sb, la, m.l_1stWon + m.l_2ndWon, m.l_svpt)):
            p.aces = p.aces * keep + aces
            p.exp = p.exp * keep + base * l_opp
            r = p.surf.setdefault(s, [0.0, 0.0])
            r[0] = r[0] * keep + aces
            r[1] = r[1] * keep + base * l_opp * s_own
            if won == won:
                p.won, p.pts = p.won * keep + won, p.pts * keep + pts
            p.n += 1
            if not m.retired and m.best_of == 3:
                p.recent.append(aces)
                del p.recent[:-SIMPLE_WINDOW]
        for p, aces, base, s_opp in ((a, m.l_ace, base_b, sb * fb), (b, m.w_ace, base_a, sa * fa)):
            p.allowed = p.allowed * keep + aces
            p.allowed_exp = p.allowed_exp * keep + base * s_opp
    for key, aces, exp in waiting:   # the last round in the data
        event[key][0] += aces
        event[key][1] += exp
    f = pd.DataFrame(out, columns=["log_server", "log_returner", "log_event", "hold", "simple", "n"], index=df.index)
    return f, players


def features_row(sa, sb, la, lb, fa, fb):
    """(server part, returner part) of the match's ace rate, on the log scale. Adding them
    gives log(average of 'A serving to B' and 'B serving to A')."""
    server = math.log((sa * fa + sb * fb) / 2)
    both = math.log((sa * fa * lb + sb * fb * la) / 2)
    return server, both - server


def simple_average(a, b):
    """Baseline: A's average aces per match plus B's, from their last 20 best-of-3s."""
    if not a.recent or not b.recent:
        return np.nan
    return sum(a.recent) / len(a.recent) + sum(b.recent) / len(b.recent)


def build(df, settings=None, elo_gap=None):
    """Matches plus features plus the actual total. Slow part is Elo, so elo_gap can be passed in."""
    if elo_gap is None:
        elo_gap = run_elo(df, ELO_PARAMS)[0]["elo_gap"]
    f, players = ace_features(df, settings)
    t = pd.concat([df[["date", "tourney_name", "level", "surface", "best_of", "round", "retired",
                       "winner_name", "loser_name", "court_speed"]], f], axis=1)
    t["gap"] = np.abs(np.asarray(elo_gap)) / 400.0
    t["total"] = df["w_ace"] + df["l_ace"]
    short_sets = df["tourney_name"].str.contains(r"next ?gen", case=False)   # first to 4 games: not normal tennis
    t["usable"] = ~short_sets & has_stats(df) & ~df["retired"] & df["level"].isin(LEVELS) & (f["n"] >= MIN_STATS)
    return t, players


def _surface_columns(t):
    return [("clay", (t["surface"] == "Clay").astype(float)), ("grass", (t["surface"] == "Grass").astype(float))]


# What each version of the model is allowed to look at. aces_evaluate.py compares them.
def design(t, version="full"):
    """Table of inputs for the average-aces formula."""
    bo5 = (t["best_of"] == 5).astype(float)
    x = [("constant", np.ones(len(t))), ("best_of_5", bo5)] + _surface_columns(t)
    if version == "surface average":
        return _matrix(x)
    if version == "simple averages":
        return _matrix(x + [("log_simple", np.log(t["simple"] + 1.0))])
    parts = version.split("+") if version != "full" else ["server", "returner", "court", "event", "length"]
    if "server" in parts:
        x.append(("server", t["log_server"]))
    if "returner" in parts:
        x.append(("returner", t["log_returner"]))
    if "court" in parts:
        x.append(("court_speed", t["court_speed"]))
    if "event" in parts:
        x.append(("this_event", t["log_event"]))
    if "length" in parts:
        x += [("gap", t["gap"]), ("gap_squared", t["gap"] ** 2), ("gap_best_of_5", t["gap"] * bo5),
              ("hold", t["hold"])]
    return _matrix(x)


def spread_design(t, version="full"):
    """Inputs for the spread: some matches are harder to call than others."""
    bo5 = (t["best_of"] == 5).astype(float)
    x = [("constant", np.ones(len(t))), ("best_of_5", bo5)] + _surface_columns(t)
    if version not in ("surface average", "simple averages"):
        x += [("server", t["log_server"]), ("gap", t["gap"])]
    return _matrix(x)


def _matrix(pairs):
    return [n for n, _ in pairs], np.column_stack([np.asarray(v, float) for _, v in pairs])


def _nb_nll(theta, x, z, y, k):
    """Average negative log likelihood of a negative binomial, and its gradient."""
    mu, r = np.exp(np.clip(x @ theta[:k], -5, 6)), np.exp(np.clip(-(z @ theta[k:]), -5, 10))
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    d_mu = (y - mu) * r / (r + mu)                    # d ll / d log mu
    d_r = r * (digamma(y + r) - digamma(r) + np.log(r / (r + mu)) + (mu - y) / (r + mu))
    grad = np.concatenate([x.T @ d_mu, -(z.T @ d_r)])
    return -ll.mean(), -grad / len(y)


def fit(t, version="full"):
    """Fit the formula on the matches in t. Returns a small dict that can be saved as JSON."""
    names, x = design(t, version)
    znames, z = spread_design(t, version)
    y = t["total"].to_numpy(float)
    start = np.zeros(x.shape[1] + z.shape[1])
    start[0], start[x.shape[1]] = math.log(y.mean()), math.log(0.2)
    res = minimize(_nb_nll, start, args=(x, z, y, x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
    k = x.shape[1]
    return {"version": version, "mean": dict(zip(names, res.x[:k].tolist())),
            "spread": dict(zip(znames, res.x[k:].tolist())), "matches": len(t)}


def predict(model, t):
    """(average aces, r) per match. r sets the spread: variance = average + average^2 / r."""
    _, x = design(t, model["version"])
    _, z = spread_design(t, model["version"])
    mu = np.exp(x @ np.array(list(model["mean"].values())))
    return mu, np.exp(-(z @ np.array(list(model["spread"].values()))))


def log_score(mu, r, total):
    """-log(chance the model gave to the exact total). Lower is better."""
    return -nbinom.logpmf(np.asarray(total), r, r / (r + mu))


def prob_over(mu, r, line):
    """Chance of MORE aces than the line. For a whole-number line, landing exactly on it is a push."""
    return nbinom.sf(np.floor(line), r, r / (r + mu))


def prob_under(mu, r, line):
    return nbinom.cdf(np.ceil(line) - 1, r, r / (r + mu))


def middle_line(mu, r):
    """The .5 line with an over chance closest to 50%."""
    m = nbinom.median(r, r / (r + mu))
    hi, lo = m + 0.5, np.maximum(m - 0.5, 0.5)
    return np.where(np.abs(prob_over(mu, r, hi) - 0.5) < np.abs(prob_over(mu, r, lo) - 0.5), hi, lo)


def fit_rows(t):
    return t[t["usable"] & (t["date"] >= FIT_START) & (t["date"] < FIT_END)]
