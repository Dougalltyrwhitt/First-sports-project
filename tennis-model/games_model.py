"""
TOTAL GAMES MODEL: how many games will the match last?

Separate from the match winner and aces models. It borrows their ratings and
court speeds, and changes nothing in them.

How a prediction is built
-------------------------
Total games is an awkward number: a match is either two sets (12 to 26 games) or
three (18 to 39), so the average alone says little. Instead of guessing the average,
this plays the match out on paper:

1. SERVE LEVEL. What share of points will the server win, averaged over the two
   players? High (big servers, fast court) means few breaks, long sets, tie-breaks.
   It comes from each player's serve and return ratings (allowing for opponents and
   courts, recent matches counting most), the court's history, and how this event has
   played in earlier rounds.
2. GAP. How much better is one player? A big gap means short matches. It comes from
   the Elo gap and from the same serve and return ratings.
3. With those two numbers, the exact chance of every set score and match length is
   worked out: points make games, games make sets, sets make the match.
4. Nobody plays to their average every day, so the gap and serve level are allowed to
   wobble. The size of the wobble, and how much each input counts, are fitted on past
   matches (2021-2023).
5. A small correction. Playing it out on paper gives slightly too many long matches (in
   real life, whoever wins the first set wins the second more often than it expects), so
   long totals are marked down a touch, by an amount also fitted on 2021-2023.

Honesty rule: every number used for a match comes from earlier matches only.
Retired matches are not used to fit or score totals, but still teach the ratings.
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from aces_model import ELO_PARAMS, FIT_END, FIT_START, LEVELS, MIN_STATS, has_stats
from court_speed import court_name
from elo_model import run_elo

START_LEVEL = {"Hard": 0.635, "Clay": 0.605, "Grass": 0.655}   # serve points won; soon replaced by data
SURFACE_POINTS = 200_000.0   # how much data those start values count for
SIMPLE_WINDOW = 20           # simple baseline: each player's last 20 best-of-3 matches

# Picked on 2021-2023 by games_evaluate.py --tune
SETTINGS = {
    "memory": 20,            # a match this many matches ago counts half as much as today's
    "prior": 600.0,          # serve points of "average player" mixed into each rating
    "court_prior": 3000.0,   # same, for a court's history
    "event_prior": 3000.0,   # same, for earlier rounds of this event
}

S_GRID = np.linspace(0.46, 0.80, 35)     # serve level
D_GRID = np.linspace(0.0, 0.24, 33)      # half the gap between the players' serve points won
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(7)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


# ============================================================ the match, played out on paper

def hold_chance(p):
    """Chance of winning a service game when winning each point with chance p."""
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * (p * q) ** 3 * p * p / (p * p + q * q)


def tiebreak_chance(pa, pb):
    """Chance A wins a first-to-7 tie-break in which A serves first."""
    state, won = {(0, 0): np.ones_like(pa)}, 0.0
    for n in range(12):
        a_serves = (n + 1) // 2 % 2 == 0
        p = pa if a_serves else 1 - pb
        new = defaultdict(lambda: 0.0)
        for (a, b), c in state.items():
            new[(a + 1, b)] = new[(a + 1, b)] + c * p
            new[(a, b + 1)] = new[(a, b + 1)] + c * (1 - p)
        won = won + sum(c for (a, _), c in new.items() if a == 7)
        state = {k: c for k, c in new.items() if max(k) < 7}
    both, neither = pa * (1 - pb), (1 - pa) * pb      # from 6-6, points come one on each serve
    return won + state[(6, 6)] * both / (both + neither)


def set_scores(pa, pb):
    """{(A won the set, games in it): chance} when A serves first."""
    ha, hb, out = hold_chance(pa), hold_chance(pb), defaultdict(lambda: 0.0)
    state = {(0, 0): np.ones_like(pa)}
    for n in range(12):
        p = ha if n % 2 == 0 else 1 - hb
        new = defaultdict(lambda: 0.0)
        for (a, b), c in state.items():
            for k, x in (((a + 1, b), p), ((a, b + 1), 1 - p)):
                if max(k) >= 6 and abs(k[0] - k[1]) >= 2:
                    out[(k[0] > k[1], sum(k))] = out[(k[0] > k[1], sum(k))] + c * x
                else:
                    new[k] = new[k] + c * x
        state = new
    tb = tiebreak_chance(pa, pb)
    out[(True, 13)] = state[(6, 6)] * tb
    out[(False, 13)] = state[(6, 6)] * (1 - tb)
    return out


def match_table(sets_to_win):
    """chance[serve level, gap, total games] on the grid."""
    s, d = np.meshgrid(S_GRID, D_GRID, indexing="ij")
    pa, pb = np.clip(s + d, 0.02, 0.98), np.clip(s - d, 0.02, 0.98)
    first = set_scores(pa, pb)                                             # A serves first in the set
    second = {(not w, g): c for (w, g), c in set_scores(pb, pa).items()}   # B serves first
    size = 13 * (2 * sets_to_win - 1) + 1
    total = np.zeros(s.shape + (size,))
    state = {(0, 0, a_first): {0: np.full(s.shape, 0.5)} for a_first in (True, False)}
    for _ in range(2 * sets_to_win - 1):
        new = defaultdict(lambda: defaultdict(lambda: 0.0))
        for (a, b, a_first), games in state.items():
            for (a_won, g), c in (first if a_first else second).items():
                na, nb = a + a_won, b + (not a_won)
                nxt = a_first if g % 2 == 0 else not a_first
                for so_far, x in games.items():
                    if max(na, nb) == sets_to_win:
                        total[:, :, so_far + g] += x * c
                    else:
                        cell = new[(na, nb, nxt)]
                        cell[so_far + g] = cell[so_far + g] + x * c
        state = new
    return total


_TABLES = {}


def table(best_of):
    if best_of not in _TABLES:
        _TABLES[best_of] = match_table(3 if best_of == 5 else 2)
    return _TABLES[best_of]


# ============================================================ what we know before the match

class GamesProfile:
    """One player's serve and return ratings: points won above what an average player would have."""
    __slots__ = ("srv", "srv_pts", "ret", "ret_pts", "n", "recent")

    def __init__(self):
        self.srv = self.srv_pts = self.ret = self.ret_pts = 0.0
        self.n = 0
        self.recent = []     # total games in recent completed best-of-3s (simple baseline only)

    def serve(self, prior):
        return self.srv / (self.srv_pts + prior)

    def returning(self, prior):
        return self.ret / (self.ret_pts + prior)


class Ratings(defaultdict):
    """player id -> GamesProfile, plus what's known about surfaces, courts and events. For pricing new matches."""
    def __init__(self):
        super().__init__(GamesProfile)
        self.base = {s: [v * SURFACE_POINTS, SURFACE_POINTS] for s, v in START_LEVEL.items()}
        self.court, self.event = defaultdict(lambda: [0.0, 0.0]), defaultdict(lambda: [0.0, 0.0])
        self.going_in = {}      # (event, surface) -> the court's history just before that event began


def total_games(df):
    """
    Games in each finished match, else NaN. A tie-break set is 13 games. Matches with a
    first-to-10 tie-break instead of a final set, or a score that isn't complete, are left out.
    Before 2022 some Slams had no tie-break in the final set; those sets are cut to 13 games.
    """
    out = np.full(len(df), np.nan)
    for i, (score, best_of, retired) in enumerate(zip(df["score"], df["best_of"], df["retired"])):
        if retired or "[" in score:
            continue
        sets = [(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", score)]
        need = 3 if best_of == 5 else 2
        if sum(a > b for a, b in sets) != need or sum(b > a for a, b in sets) >= need:
            continue
        ok = all(6 <= max(x) <= 7 and (max(x) == 7 or max(x) - min(x) >= 2) for x in sets[:-1])
        last = sets[-1]
        long_ok = best_of == 5 and last[0] - last[1] == 2
        if ok and ((last[0] == 6 and last[1] <= 4) or (last[0] == 7 and last[1] in (5, 6)) or long_ok):
            out[i] = sum(sum(x) for x in sets[:-1]) + min(sum(last), 13)
    return out


def games_features(df, totals, settings=None):
    """Walk through every match in order. Returns (features known BEFORE each match, Ratings today)."""
    st = {**SETTINGS, **(settings or {})}
    keep, prior = 0.5 ** (1.0 / st["memory"]), st["prior"]
    players = Ratings()
    base, court, event = players.base, players.court, players.event
    names = {n: court_name(n) for n in df["tourney_name"].unique()}
    ok, out = has_stats(df), np.full((len(df), 8), np.nan)
    wait_event, wait_court, now, today = [], [], None, None
    cols = ["date", "winner_id", "loser_id", "tourney_id", "tourney_name", "round", "surface", "best_of",
            "w_svpt", "l_svpt", "w_1stWon", "w_2ndWon", "l_1stWon", "l_2ndWon"]

    def add_event():
        for k, x, n in wait_event:
            event[k][0] += x
            event[k][1] += n
        wait_event.clear()

    def add_court():
        for k, s, x, won, n in wait_court:
            court[k][0] += x
            court[k][1] += n
            base[s][0] += won
            base[s][1] += n
        wait_court.clear()

    for i, m in enumerate(df[cols].itertuples(index=False)):
        if (m.tourney_id, m.round) != now:        # matches in the same round don't know about each other
            add_event()
            now = (m.tourney_id, m.round)
        if m.date != today:                       # a court's history is earlier tournaments only
            add_court()
            today = m.date
        a, b, s = players[m.winner_id], players[m.loser_id], m.surface
        level = base[s][0] / base[s][1]
        ck, ek = (names[m.tourney_name], s), (m.tourney_id, s)
        c = court[ck][0] / (court[ck][1] + st["court_prior"])
        e = event[ek][0] / (event[ek][1] + st["event_prior"])
        players.going_in.setdefault(ek, c)
        sa, sb, ra, rb = a.serve(prior), b.serve(prior), a.returning(prior), b.returning(prior)
        simple = np.mean(a.recent) + np.mean(b.recent) if a.recent and b.recent else np.nan
        out[i] = (level, (sa + sb) / 2, (ra + rb) / 2, c, e, (sa + ra - sb - rb) / 2, simple / 2, min(a.n, b.n))
        if ok[i]:
            here, extra, points = level + c + e, 0.0, 0.0
            for p, q, s_own, r_opp, won, n in (
                    (a, b, sa, rb, m.w_1stWon + m.w_2ndWon, m.w_svpt), (b, a, sb, ra, m.l_1stWon + m.l_2ndWon, m.l_svpt)):
                if won != won:
                    continue
                p.srv, p.srv_pts = p.srv * keep + won - n * (here - r_opp), p.srv_pts * keep + n
                q.ret, q.ret_pts = q.ret * keep + n * (here + s_own) - won, q.ret_pts * keep + n
                extra += won - n * (level + s_own - r_opp)
                points += n
            won_all = m.w_1stWon + m.w_2ndWon + m.l_1stWon + m.l_2ndWon
            if won_all == won_all:
                wait_event.append((ek, extra - points * c, points))
                wait_court.append((ck, s, extra, won_all, points))
            a.n += 1
            b.n += 1
        if m.best_of == 3 and totals[i] == totals[i]:
            for p in (a, b):
                p.recent.append(totals[i])
                del p.recent[:-SIMPLE_WINDOW]
    add_event()
    add_court()
    return pd.DataFrame(out, columns=["level_now", "serve", "return", "court", "event", "sr_gap", "simple", "n"],
                        index=df.index), players


def match_features(ratings, id_a, id_b, tournament, surface, event_id=None):
    """The same features for a match that hasn't been played. event_id: this event's tourney_id if it has begun."""
    prior = SETTINGS["prior"]
    a, b = ratings[id_a], ratings[id_b]
    sa, sb, ra, rb = a.serve(prior), b.serve(prior), a.returning(prior), b.returning(prior)
    key = (event_id, surface)
    history = ratings.court.get((court_name(tournament), surface), (0.0, 0.0))
    here = ratings.event.get(key, (0.0, 0.0))
    level = ratings.base[surface]
    return {"level_now": level[0] / level[1], "serve": (sa + sb) / 2, "return": (ra + rb) / 2,
            "court": ratings.going_in.get(key, history[0] / (history[1] + SETTINGS["court_prior"])),
            "event": here[0] / (here[1] + SETTINGS["event_prior"]), "sr_gap": (sa + ra - sb - rb) / 2,
            "n": min(a.n, b.n)}


def build(df, settings=None, elo_gap=None):
    """Matches plus features plus the real total. elo_gap can be passed in to save time."""
    if elo_gap is None:
        elo_gap = run_elo(df, ELO_PARAMS)[0]["elo_gap"]
    totals = total_games(df)
    f, players = games_features(df, totals, settings)
    t = pd.concat([df[["date", "tourney_name", "level", "surface", "best_of", "round", "winner_name", "loser_name",
                       "court_speed"]], f], axis=1)
    t["gap"] = np.asarray(elo_gap) / 400.0     # winner's side; only used in ways where the side can't matter
    t["total"] = totals
    short_sets = df["tourney_name"].str.contains(r"next ?gen", case=False)
    t["usable"] = (~short_sets & has_stats(df) & t["total"].notna() & df["level"].isin(LEVELS)
                   & df["best_of"].isin([3, 5]) & (f["n"] >= MIN_STATS))
    return t, players


# ============================================================ inputs -> chances

VERSIONS = {   # what each version may look at; games_evaluate.py compares them
    "surface average": ((), ()),
    "simple averages": (("simple",), ()),
    "gap": ((), ("elo",)),
    "gap+players": (("serve", "return"), ("elo", "sr")),
    "gap+players+court": (("serve", "return", "court", "court_speed"), ("elo", "sr")),
    "full": (("serve", "return", "court", "court_speed", "event"), ("elo", "sr")),
}


def _inputs(t, version):
    level_in, gap_in = VERSIONS[version]
    bo5 = (t["best_of"] == 5).to_numpy(float)
    one = np.ones(len(t))
    lv = [("constant", one), ("best_of_5", bo5), ("clay", (t["surface"] == "Clay").to_numpy(float)),
          ("grass", (t["surface"] == "Grass").to_numpy(float)),
          ("challenger", (t["level"] == "Challenger").to_numpy(float))]
    lv += [(c, t[c].to_numpy(float) / (100 if c == "simple" else 1)) for c in level_in]
    if "elo" in gap_in:
        lv.append(("size_of_gap", np.abs(t["gap"].to_numpy(float)) / 10))
    gp = [(c, t[k].to_numpy(float) / d) for c, k, d in (("elo", "gap", 10), ("sr", "sr_gap", 1)) if c in gap_in]
    wob = [("constant", one), ("best_of_5", bo5)]
    return lv, gp, wob


def _lookup(tab, s, d, y=None):
    """
    Read the table between its grid points. With y: (chance of that total, and how fast it
    changes with s and with d, which the fitting needs). Without y: the chance of every total.
    """
    hs, hd = S_GRID[1] - S_GRID[0], D_GRID[1] - D_GRID[0]
    i = np.clip((s - S_GRID[0]) / hs, 0, len(S_GRID) - 1.001)
    j = np.clip(np.abs(d) / hd, 0, len(D_GRID) - 1.001)    # it doesn't matter which player is better
    i0, j0 = i.astype(int), j.astype(int)
    fi, fj = i - i0, j - j0
    if y is None:
        fi, fj = fi[:, None], fj[:, None]
        return ((1 - fi) * ((1 - fj) * tab[i0, j0] + fj * tab[i0, j0 + 1])
                + fi * ((1 - fj) * tab[i0 + 1, j0] + fj * tab[i0 + 1, j0 + 1]))
    c00, c01, c10, c11 = tab[i0, j0, y], tab[i0, j0 + 1, y], tab[i0 + 1, j0, y], tab[i0 + 1, j0 + 1, y]
    low, high = (1 - fj) * c00 + fj * c01, (1 - fj) * c10 + fj * c11
    by_d = ((1 - fi) * (c01 - c00) + fi * (c11 - c10)) / hd * np.sign(d)
    return (1 - fi) * low + fi * high, (high - low) / hs, by_d


def _parts(theta, xs, xg, xw, base):
    a, b, k = xs.shape[1], xs.shape[1] + xg.shape[1], xw.shape[1]
    return base + xs @ theta[:a], xg @ theta[a:b], np.exp(xw @ theta[b:b + k]), np.exp(xw @ theta[b + k:])


def _wobbles():
    """(gap wobble, serve level wobble, weight): 7 x 3 typical days, instead of simulating thousands."""
    return [(zd, zs, wd * ws) for zd, wd in zip(NODES, WEIGHTS)
            for zs, ws in ((-np.sqrt(3), 1 / 6), (0.0, 2 / 3), (np.sqrt(3), 1 / 6))]


def _loss(theta, xs, xg, xw, base, best_of, y):
    """Average -log(chance of the real total), and its slope for each weight."""
    s, d, wob_d, wob_s = _parts(theta, xs, xg, xw, base)
    p, by_s, by_d, by_wd, by_ws = (np.zeros(len(s)) for _ in range(5))
    for five in (False, True):
        r = np.flatnonzero((best_of == 5) == five)
        for zd, zs, w in _wobbles() if len(r) else ():
            c, cs, cd = _lookup(table(5 if five else 3), s[r] + zs * wob_s[r], d[r] + zd * wob_d[r], y[r])
            p[r] += w * c
            by_s[r] += w * cs
            by_d[r] += w * cd
            by_wd[r] += w * cd * zd * wob_d[r]
            by_ws[r] += w * cs * zs * wob_s[r]
    p = np.maximum(p, 1e-9)
    slope = np.concatenate([xs.T @ (by_s / p), xg.T @ (by_d / p), xw.T @ (by_wd / p), xw.T @ (by_ws / p)])
    return -np.log(p).mean(), -slope / len(y)


def _arrays(t, version):
    lv, gp, wob = _inputs(t, version)
    stack = lambda pairs: np.column_stack([v for _, v in pairs]) if pairs else np.zeros((len(t), 0))
    return ([n for n, _ in lv], [n for n, _ in gp], stack(lv), stack(gp), stack(wob),
            t["level_now"].to_numpy(float), t["best_of"].to_numpy())


def fit(t, version="full"):
    """Fit the formula on the matches in t. Returns a small dict that can be saved as JSON."""
    ln, gn, xs, xg, xw, base, bo = _arrays(t, version)
    y = t["total"].to_numpy(int)
    start = np.concatenate([[1.0 if n in ("serve", "court", "event") else -1.0 if n == "return" else 0.0 for n in ln],
                            [0.4 if n == "elo" else 0.3 for n in gn], [np.log(0.04), 0.0, np.log(0.02), 0.0]])

    res = minimize(_loss, start, args=(xs, xg, xw, base, bo, y), jac=True, method="L-BFGS-B",
                   bounds=[(-8, 8)] * len(start), options={"maxiter": 500, "ftol": 1e-10})
    th = res.x
    a, b = len(ln), len(ln) + len(gn)
    model = {"version": version, "serve_level": dict(zip(ln, th[:a].tolist())),
             "gap": dict(zip(gn, th[a:b].tolist())), "wobble": th[b:].tolist(), "tilt": {"3": 0.0, "5": 0.0},
             "matches": len(t)}
    p = predict(model, t)
    for five, key in ((False, "3"), (True, "5")):
        r = (bo == 5) == five
        if r.sum() >= 200:
            model["tilt"][key] = float(minimize_scalar(lambda c: log_score(_tilt(p[r], c), y[r]).mean(),
                                                       bounds=(-0.1, 0.1), method="bounded").x)
    return model


def _tilt(p, c):
    p = p * np.exp(np.asarray(c).reshape(-1, 1) * (np.arange(p.shape[1]) - 25))
    return p / p.sum(axis=1, keepdims=True)


def predict(model, t):
    """chance[match, total games], totals 0 to 65."""
    _, _, xs, xg, xw, base, bo = _arrays(t, model["version"])
    theta = np.array(list(model["serve_level"].values()) + list(model["gap"].values()) + model["wobble"])
    s, d, wob_d, wob_s = _parts(theta, xs, xg, xw, base)
    p = np.zeros((len(t), 66))
    for five in (False, True):
        r = np.flatnonzero((bo == 5) == five)
        tab = table(5 if five else 3)
        for zd, zs, w in _wobbles() if len(r) else ():
            p[r, :tab.shape[2]] += w * _lookup(tab, s[r] + zs * wob_s[r], d[r] + zd * wob_d[r])
    return _tilt(p, np.where(bo == 5, model["tilt"]["5"], model["tilt"]["3"]))


def log_score(p, total):
    return -np.log(np.maximum(p[np.arange(len(p)), np.asarray(total, int)], 1e-9))


def average(p):
    return p @ np.arange(p.shape[1])


def prob_over(p, line):
    """Chance of MORE games than the line (one line per match, or the same for all)."""
    return (p * (np.arange(p.shape[1])[None, :] > np.broadcast_to(line, len(p))[:, None])).sum(axis=1)


def middle_line(p):
    """The .5 line with an over chance closest to 50%."""
    over = 1 - np.cumsum(p, axis=1)            # over[:, k] = chance of more than k.5
    return np.abs(over - 0.5).argmin(axis=1) + 0.5


def fit_rows(t):
    return t[t["usable"] & (t["date"] >= FIT_START) & (t["date"] < FIT_END)]
