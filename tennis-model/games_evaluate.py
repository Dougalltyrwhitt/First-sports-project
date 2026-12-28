"""
TOTAL GAMES: is the model any good? Tested the same honest way as evaluate.py.

    2015-2020  warm-up: ratings and courts learn, nothing is scored
    2021-2023  tuning: the formula's weights and settings are picked here
    2024 on    test: matches the formula never saw

LOG SCORE: -log(the chance the model gave to the exact number of games). Lower is better.
AVERAGE MISS: how many games the prediction was out by, on average.
OVER/UNDER LOG LOSS: the same score for "over or under this line?". A coin flip is 0.693.

There are no bookie total games odds here, so this CANNOT say whether the model beats a
bookie. It only says whether its chances are accurate, and which inputs help.

Usage (from the tennis-model folder):
    python games_evaluate.py          # test (about a minute); saves outputs/games_model.json
    python games_evaluate.py --tune   # try different memory settings on 2021-2023 only
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from aces_evaluate import noise, ou_loss
from games_model import (ELO_PARAMS, FIT_END, SETTINGS, average, build, fit, fit_rows, log_score, middle_line, predict,
                         prob_over)
from elo_model import OUTPUT_DIR, load_matches, run_elo

MODEL_FILE = os.path.join(OUTPUT_DIR, "games_model.json")
STEPS = [("Surface average", "surface average"), ("Simple averages (last 20)", "simple averages"),
         ("Gap between the players", "gap"), ("+ serve and return", "gap+players"),
         ("+ court", "gap+players+court"), ("+ earlier rounds (full model)", "full")]


def try_setting(job):
    df, gap, s = job
    rows = fit_rows(build(df, s, gap)[0])
    return log_score(predict(fit(rows), rows), rows["total"]).mean(), s


def tune(df, gap):
    keep = (df["date"] < FIT_END).to_numpy()   # the test years are never looked at here
    df, gap = df[keep], gap[keep]
    settings = [dict(zip(SETTINGS, v)) for v in product([20, 30, 45], [600.0, 1200.0], [3000.0, 6000.0],
                                                      [1500.0, 3000.0])]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = sorted(pool.map(try_setting, [(df, gap, s) for s in settings]), key=lambda x: x[0])
    for score, s in results:
        print(f"  {score:.5f}  {s}")
    print(f"\nBest on 2021-2023: {results[0][1]}\nIn use now: {SETTINGS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    df = load_matches()
    gap = run_elo(df, ELO_PARAMS)[0]["elo_gap"].to_numpy()
    if args.tune:
        return tune(df, gap)

    t, _ = build(df, None, gap)
    train, test = fit_rows(t), t[t["usable"] & (t["date"] >= FIT_END)]
    y = test["total"].to_numpy(int)
    print(f"\nFitted on {len(train):,} matches (2021-2023). Tested on {len(test):,} "
          f"({test['date'].min():%b %Y} to {test['date'].max():%b %Y}).")
    with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        models = dict(zip([v for _, v in STEPS], pool.map(fit, [train] * len(STEPS), [v for _, v in STEPS])))
    p = {v: predict(m, test) for v, m in models.items()}
    score = {v: log_score(x, y) for v, x in p.items()}

    print("\n1. DOES EACH PART HELP? (test matches, lower is better)")
    line = middle_line(p["surface average"])
    print(f"{'':32s}{'log score':>10s}{'change':>9s}{'noise':>8s}{'avg miss':>10s}{'over/under log loss':>21s}")
    before = None
    for label, v in STEPS:
        change = "" if before is None else f"{(score[v] - before).mean():+9.4f}{noise(score[v] - before):8.4f}"
        ou = ou_loss(prob_over(p[v], line), y > line).mean()
        print(f"{label:32s}{score[v].mean():10.4f}{change:17s}{np.abs(y - average(p[v])).mean():10.2f}{ou:21.4f}")
        before = score[v]
    print("(over/under: the line where the surface average says 50/50)")
    full = p["full"]

    print("\n2. ARE THE CHANCES HONEST? Over/under at the model's own middle line, and away from it")
    mid = middle_line(full)
    for step in (-6, -4, -2, 0, 2, 4, 6):
        print(f"  middle {step:+d}: model says over {prob_over(full, mid + step).mean():.1%}, "
              f"actually over {(y > mid + step).mean():.1%}")
    print("\n   The side the model prefers, at the surface average line:")
    q, over = prob_over(full, line), y > line
    fav, won = np.maximum(q, 1 - q), (q > 0.5) == over
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.01)):
        k = (fav >= lo) & (fav < hi)
        if k.any():
            print(f"  model says {lo:.0%}-{min(hi, 1):.0%}: {k.sum():6,} matches, model average {fav[k].mean():.1%}, "
                  f"actually won {won[k].mean():.1%} (noise {noise(won[k].astype(float)):.1%})")

    print("\n3. BY LEVEL, SURFACE AND YEAR")
    d = score["full"] - score["gap"]
    print(f"{'':18s}{'matches':>8s}{'real avg':>10s}{'model avg':>10s}{'log score v gap only':>22s}{'noise':>8s}"
          f"{'over middle: model / real':>28s}")
    slam = np.where(test["level"] == "Grand Slam", " bo" + test["best_of"].astype(int).astype(str), "")
    pm, avg = prob_over(full, mid), average(full)
    for g in (test["level"] + slam, test["surface"], test["date"].dt.year.astype(str)):
        for name in sorted(g.unique()):
            k = (g == name).to_numpy()
            print(f"{name:18s}{k.sum():8,}{y[k].mean():10.2f}{avg[k].mean():10.2f}{d[k].mean():+22.4f}{noise(d[k]):8.4f}"
                  f"{pm[k].mean():18.1%} / {(y > mid)[k].mean():.1%}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(MODEL_FILE, "w") as f:
        json.dump(models["full"], f, indent=2)
    print("\nWeights:", json.dumps({k: v for k, v in models["full"].items() if k != "matches"}))
    print("Saved outputs/games_model.json.")


if __name__ == "__main__":
    main()
