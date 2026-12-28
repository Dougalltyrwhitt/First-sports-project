"""
TOTAL GAMES: does the model know anything Betfair's price doesn't?

Uses the small file made by count_markets.py (outputs/total_games_prices.gz). Run:
    python games_evaluate.py          # once, saves outputs/games_model.json
    python games_market_check.py      # or add the path of the prices file

1. NEAR THE START. One line per match: the one closest to 50/50 among those traded in the
   last few hours. Whose over/under chance is more accurate? Then: does mixing some of the
   model into Betfair's price help? The mix is picked on one half of the period and scored on
   the other half.
2. PRETEND BETS at that price, after commission. Compared with always betting under, and with
   fake models. If only the over traded, the under price is worked out from it, and may never
   have been on offer, so bets on a side that really traded are shown separately.
3. CLV: a price about 24, 6 or 2 hours out against a later price on the SAME line. Compared with "fake"
   models (the real model's opinions shuffled between matches), because old prices are jumpy
   and even a fake model gets some CLV just from them settling down.

The line, windows and edges were fixed before any result was looked at; the comparisons in
part 2 were added after the first run, to check whether a good result was real. The file has last traded prices only:
no amounts, and no telling whether you could really have got that price.
"""

import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import betfair_check as bc
from aces_evaluate import noise, ou_loss
from count_markets import CLOSE_HOURS, HOUR, total_lines
from elo_model import OUTPUT_DIR, load_matches
from games_evaluate import MODEL_FILE
from games_model import build, predict, prob_over

LOW, HIGH = 0.25, 0.75       # prices outside this are long shots or freaks, not the main line
BOOK = (0.95, 1.05)          # when both sides traded, their prices must add up to this
WINDOWS = {"last 12 hours": CLOSE_HOURS, "last hour": 1}
BET_TIMES = {"about 24h out (18-30h)": (30, 18), "about 6h out (4-8h)": (8, 4), "about 2h out (1-3h)": (3, 1)}
EDGES = (0.0, 0.03, 0.05, 0.10)
N_FAKE = 500


def over_chance(sides, off, far, near):
    """(chance of over, hours before the start, both sides?) from the last trades in a window, or None."""
    got = {}
    for side, hist in sides.items():
        h = [x for x in hist if off - far * HOUR <= x[0] < off - near * HOUR]
        if h and h[-1][1] > 1:
            got[side] = h[-1]
    if not got:
        return None
    age = (off - max(t for t, _ in got.values())) / HOUR
    if len(got) == 2:
        o, u = 1 / got["over"][1], 1 / got["under"][1]
        if not BOOK[0] <= o + u <= BOOK[1]:
            return None
        p = o / (o + u)
    else:
        p = 1 / got["over"][1] if "over" in got else 1 - 1 / got["under"][1]
    return (p, age, len(got) == 2) if LOW <= p <= HIGH else None


def main_line(lines, off, far, near=0):
    found = [(abs(g[0] - 0.5), line, g) for line, s in lines.items() if (g := over_chance(s, off, far, near))]
    return min(found)[1:] if found else None


def load_prices(path):
    totals, winners = [], {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for text in f:
            m = json.loads(text)
            if m["type"] == "COMBINED_TOTAL":
                totals.append(m)
            elif m["type"] == "MATCH_ODDS":
                winners[m["event_id"]] = m
    return totals, winners


def attach(totals, winners, df, t):
    """One row per match: Betfair market + the model's features for that match."""
    rows = []
    for m in {m["event_id"]: m for m in totals}.values():
        w = winners[m["event_id"]]
        off = pd.Timestamp(m["used_start"], unit="ms")
        rows.append({"market": m, "off": off, "day": off.normalize(), "name_a": w["runners"][0]["name"],
                     "name_b": w["runners"][1]["name"], "event_id": m["event_id"]})
    df["est_date"] = bc.estimated_day(df)
    bf, _ = bc.match_names(pd.DataFrame(rows), df)
    where = defaultdict(list)
    for i, d, a, b in df[["date", "winner_id", "loser_id"]].itertuples():
        where[frozenset((int(a), int(b)))].append((i, d))
    found = []
    for r in bf.itertuples():
        near = [] if pd.isna(r.id_a) or pd.isna(r.id_b) else [
            i for i, d in where[frozenset((int(r.id_a), int(r.id_b)))]
            if bc.SAME_MATCH_DAYS[0] <= (r.day - d).days <= bc.SAME_MATCH_DAYS[1]]
        found.append(near[0] if len(near) == 1 else -1)
    bf["row"] = found
    n = len(bf)
    bf = bf[(bf["row"] >= 0)].drop_duplicates("row", keep=False)
    ok = t["usable"].reindex(bf["row"]).to_numpy()
    print(f"\n{n:,} matches with a total games market, {len(bf):,} found in the results, "
          f"{ok.sum():,} finished and with enough player stats to price.")
    bf = bf[ok].sort_values("off").reset_index(drop=True)
    bf["total"] = t.loc[bf["row"], "total"].to_numpy(int)
    return bf


def settled_right(bf):
    """Betfair's own result for each line must agree with our score, or the pairing is wrong."""
    good = np.ones(len(bf), bool)
    for i, (m, total) in enumerate(zip(bf["market"], bf["total"])):
        for r in m["runners"]:
            if r["name"].lower() == "over" and r["hc"] % 1 == 0.5 and r["status"] in ("WINNER", "LOSER"):
                good[i] &= (r["status"] == "WINNER") == (total > r["hc"])
    print(f"Betfair's settlement agrees with our score in {good.mean():.1%}; the other {(~good).sum()} are dropped.")
    return good


def ci(x):
    return f"{x.mean():+.4f} (noise {noise(x):.4f})"


def fair_over(p, line):
    """Model's chance of over when landing exactly on a whole-number line gives the money back."""
    over, under = prob_over(p, line), 1 - prob_over(p, np.asarray(line) - 0.5)
    return over / (over + under)


def logit(p):
    return np.log(p / (1 - p))


def mix(pb, pm, w):
    return 1 / (1 + np.exp(-((1 - w) * logit(pb) + w * logit(np.clip(pm, 0.01, 0.99)))))


def near_start(bf, p, label, hours):
    pick = [main_line(total_lines(m), m["used_start"], hours) for m in bf["market"]]
    pushes = [x is not None and x[0] == total for x, total in zip(pick, bf["total"])]
    pick = [None if push else x for x, push in zip(pick, pushes)]     # money back: not a win for either side
    k = np.array([x is not None for x in pick])
    line = np.array([x[0] for x in pick if x])
    pb = np.array([x[1][0] for x in pick if x])
    both = np.array([x[1][2] for x in pick if x])
    pm, over = fair_over(p[k], line), bf["total"].to_numpy()[k] > line
    lb, lm = ou_loss(pb, over), ou_loss(pm, over)
    print(f"\n1. {label.upper()}: {k.sum():,} matches ({both.sum():,} with both sides traded; "
          f"{sum(pushes)} more landed exactly on the line, money back)")
    print(f"   went over {over.mean():.1%}; Betfair said {pb.mean():.1%}, model said {pm.mean():.1%}")
    print(f"   log loss: Betfair {lb.mean():.4f}, model {lm.mean():.4f}, coin flip 0.6931")
    print(f"   model minus Betfair {ci(lm - lb)}; above zero = Betfair better")
    if both.sum() > 100:
        print(f"   both sides traded only: {ci((lm - lb)[both])}")
    bo5 = (bf["best_of"].to_numpy()[k] == 5)
    print(f"   best of 3: {ci((lm - lb)[~bo5])}   best of 5: {ci((lm - lb)[bo5])}")
    weights, half = np.arange(0, 1.01, 0.05), np.arange(len(pb)) < len(pb) // 2
    gain = np.zeros(len(pb))
    for fit_on, use in ((half, ~half), (~half, half)):
        w = min(weights, key=lambda w: ou_loss(mix(pb, pm, w), over)[fit_on].mean())
        gain[use] = (ou_loss(mix(pb, pm, w), over) - lb)[use]
        print(f"   best mix on one half: {w:.0%} model. On the other half that changes log loss by {ci(gain[use])}")
    print(f"   both halves: {ci(gain)}; below zero = the model adds something")

    print(f"2. PRETEND BETS at that price ({label}, after commission)")
    com = np.array([(m["commission"] or 5) / 100 for m in bf["market"]])[k]
    sides = [set() for _ in pick]
    for n, (m, x) in enumerate(zip(bf["market"], pick)):
        if x:
            off = m["used_start"]
            sides[n] = {s for s, h in total_lines(m)[x[0]].items() if any(off - hours * HOUR <= y[0] < off for y in h)}
    traded = [np.array([s in x for x in sides])[k] for s in ("over", "under")]

    def bets(chance_over, edge, real_only=False):
        out = []
        for chance, price, won, seen in ((chance_over, pb, over, traded[0]), (1 - chance_over, 1 - pb, ~over, traded[1])):
            win = (1 / price - 1) * (1 - com)
            bet = (chance * win - (1 - chance) > edge) & (seen | (not real_only))
            out.append(np.where(won, win, -1.0)[bet])
        return out
    under, overs = bets(np.zeros(len(pb)), 0)[1], bets(np.ones(len(pb)), 0)[0]
    print(f"   no model, always under: {under.mean():+.1%} (noise {noise(under):.1%}); always over: {overs.mean():+.1%}")
    diff, rng = logit(np.clip(pm, 0.01, 0.99)) - logit(pb), np.random.default_rng(1)
    for e in EDGES:
        x, real = np.concatenate(bets(pm, e)), np.concatenate(bets(pm, e, True))
        fakes = [np.concatenate(bets(1 / (1 + np.exp(-(logit(pb) + rng.permutation(diff)))), e)).mean()
                 for _ in range(N_FAKE)]
        print(f"   model says EV over {e:.0%}: {len(x):5,} bets, return {x.mean():+.1%} (noise {noise(x):.1%}); fakes "
              f"{np.mean(fakes):+.1%}; only where that side really traded: {len(real):,} bets, {real.mean():+.1%} "
              f"(noise {noise(real):.1%})")


def clv(bf, p, label, far, near, close_hours):
    """Bet at the last price in the window; the close is the last trade in the final `close_hours`."""
    rows = []
    for i, m in enumerate(bf["market"]):
        off, best = m["used_start"], None
        for line, s in total_lines(m).items():
            a, b = over_chance(s, off, far, near), over_chance(s, off, close_hours, 0)
            if a and b and (best is None or abs(a[0] - 0.5) < abs(best[1] - 0.5)):
                best = (line, a[0], b[0])
        if best:
            rows.append((i, *best))
    i, line, early, late = (np.array(x) for x in zip(*rows))
    i = i.astype(int)
    print(f"   {label}: {len(i):,} matches")
    com = np.array([(m["commission"] or 5) / 100 for m in bf["market"]])[i]
    diff, rng = logit(np.clip(fair_over(p[i], line), 0.01, 0.99)) - logit(early), np.random.default_rng(1)

    def value(d, e):
        chance = 1 / (1 + np.exp(-(logit(early) + d)))
        mine, price, close = (np.where(chance > early, x, 1 - x) for x in (chance, early, late))
        win = (1 / price - 1) * (1 - com)
        bet = mine * win - (1 - mine) > e
        return (close / price - 1)[bet], (close * win - (1 - close))[bet]
    for e in EDGES:
        before, after = value(diff, e)
        if len(after) < 20:
            continue
        fakes = np.array([[x.mean() for x in value(rng.permutation(diff), e)] for _ in range(N_FAKE)])
        r = [1.96 * noise(x) for x in (before, after)]
        print(f"     EV over {e:3.0%}: {len(after):4} bets | before commission {before.mean():+.1%} "
              f"({before.mean() - r[0]:+.1%} to {before.mean() + r[0]:+.1%}), fakes {fakes[:, 0].mean():+.1%} | "
              f"after {after.mean():+.1%} ({after.mean() - r[1]:+.1%} to {after.mean() + r[1]:+.1%}), "
              f"fakes {fakes[:, 1].mean():+.1%} | beats {np.mean(after.mean() > fakes[:, 1]):.0%} of fakes")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUTPUT_DIR, "total_games_prices.gz")
    totals, winners = load_prices(path)
    df = load_matches()
    t, _ = build(df)
    with open(MODEL_FILE) as f:
        model = json.load(f)
    bf = attach(totals, winners, df, t)
    bf = bf[settled_right(bf)].reset_index(drop=True)
    rows = t.loc[bf["row"]]
    bf["best_of"] = rows["best_of"].to_numpy()
    print(f"Matches from {bf['off'].min():%d %b %Y} to {bf['off'].max():%d %b %Y}.")
    p = predict(model, rows)
    for label, hours in WINDOWS.items():
        near_start(bf, p, label, hours)
    print("\n3. CLV by when you bet (brackets are 95% ranges)")
    for close, hours in (("the last hour", 1), ("the last 12 hours", CLOSE_HOURS)):
        print(f"  Close = last trade in {close}")
        for label, (far, near) in BET_TIMES.items():
            if near >= hours:
                clv(bf, p, label, far, near, hours)


if __name__ == "__main__":
    main()
