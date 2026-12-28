"""
TOTAL ACES: is the model any good? Tested the same honest way as evaluate.py.

    2015-2020  warm-up: player and court ratings learn, nothing is scored
    2021-2023  tuning: the formula's weights and settings are picked here
    2024 on    test: matches the formula never saw

The scores
----------
LOG SCORE: -log(the chance the model gave to the exact number of aces). It rewards
  getting the whole spread right, not just the average. Lower is better.
AVERAGE MISS: how many aces the prediction was out by, on average.
OVER/UNDER LOG LOSS: the same score evaluate.py uses, for "over or under this line?".
  A coin flip scores 0.693.

What it's compared with
-----------------------
  surface average   just the usual total for that surface and best of 3 / 5
  simple averages   each player's average aces in his last 20 matches, added up and
                    adjusted for surface and best of 5. Anyone can do this with a
                    stats site, so beating it is the minimum.
There are no old bookie ace odds here, so this CANNOT say whether the model beats a
bookie. It only says whether the chances it gives are accurate.

Usage (from the tennis-model folder):
    python aces_evaluate.py          # test (about a minute); saves outputs/aces_model.json
    python aces_evaluate.py --tune   # try different memory settings on 2021-2023 only
"""

import argparse
import json
import os
from itertools import product

import numpy as np

from aces_model import (ELO_PARAMS, FIT_END, SETTINGS, build, fit, fit_rows, log_score, middle_line, predict,
                        prob_over)
from elo_model import OUTPUT_DIR, load_matches, run_elo
from scipy.stats import nbinom

MODEL_FILE = os.path.join(OUTPUT_DIR, "aces_model.json")
# Each row adds one more thing the model can look at.
STEPS = [("Surface average", "surface average"), ("Simple averages (last 20)", "simple averages"),
         ("Server", "server"), ("+ returner", "server+returner"), ("+ court speed", "server+returner+court"),
         ("+ earlier rounds here", "server+returner+court+event"), ("+ match length (full model)", "full")]


def ou_loss(p_over, over):
    p = np.clip(np.where(over, p_over, 1 - p_over), 1e-12, 1)
    return -np.log(p)


def noise(diff):
    """How much an average difference could wobble by luck (one standard error)."""
    return diff.std() / np.sqrt(len(diff))


def tune(df, gap):
    keep = (df["date"] < FIT_END).to_numpy()   # the test years are never looked at here
    df, gap = df[keep], gap[keep]
    results = []
    for memory, prior, sprior in product([20, 25, 30, 40], [10.0, 20.0], [40.0, 80.0, 160.0]):
        s = {"memory": memory, "prior": prior, "surface_prior": sprior}
        rows = fit_rows(build(df, s, gap)[0])
        mu, r = predict(fit(rows), rows)
        results.append((log_score(mu, r, rows["total"]).mean(), s))
        print(f"  {s}  log score {results[-1][0]:.5f}", flush=True)
    print(f"\nBest on 2021-2023: {min(results, key=lambda x: x[0])[1]}\nIn use now: {SETTINGS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    df = load_matches()
    gap = run_elo(df, ELO_PARAMS)[0]["elo_gap"].to_numpy()
    if args.tune:
        return tune(df, gap)

    t, _ = build(df, None, gap)
    train = fit_rows(t)
    test = t[t["usable"] & (t["date"] >= FIT_END)]
    y = test["total"].to_numpy(float)
    print(f"\nFitted on {len(train):,} matches (2021-2023). Tested on {len(test):,} "
          f"({test['date'].min():%b %Y} to {test['date'].max():%b %Y}).")

    print("\n1. DOES EACH PART HELP? (test matches, lower is better)")
    print(f"{'':30s}{'log score':>10s}{'change':>9s}{'noise':>8s}{'avg miss':>10s}")
    models, scores, before = {}, {}, None
    for label, version in STEPS:
        m = models[version] = fit(train, version)
        mu, r = predict(m, test)
        s = scores[version] = log_score(mu, r, y)
        change = "" if before is None else f"{(s - before).mean():+9.4f}{noise(s - before):8.4f}"
        print(f"{label:30s}{s.mean():10.4f}{change:17s}{np.abs(y - mu).mean():10.2f}")
        before = s
    full, simple = models["full"], models["simple averages"]
    mu, r = predict(full, test)
    smu, sr = predict(simple, test)
    d = scores["full"] - scores["simple averages"]
    print(f"Full model v simple averages: {d.mean():+.4f} (noise {noise(d):.4f})")

    print("\n2. OVER OR UNDER? Line set where the SIMPLE AVERAGES say 50/50")
    line = middle_line(smu, sr)
    over, p, sp = y > line, prob_over(mu, r, line), prob_over(smu, sr, line)
    ml, sl = ou_loss(p, over), ou_loss(sp, over)
    print(f"  log loss: coin flip 0.6931, simple averages {sl.mean():.4f}, model {ml.mean():.4f} "
          f"(noise {noise(ml - sl):.4f})")
    print(f"  the side the model prefers wins {((p > 0.5) == over).mean():.1%}")
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.01)):
        fav, won = np.maximum(p, 1 - p), (p > 0.5) == over
        k = (fav >= lo) & (fav < hi)
        print(f"  model says {lo:.0%}-{min(hi, 1):.0%}: {k.sum():6,} matches, model average {fav[k].mean():.1%}, "
              f"actually won {won[k].mean():.1%}")

    print("\n3. ARE THE CHANCES HONEST AT OTHER LINES? (line moved away from the model's own middle)")
    mid = middle_line(mu, r)
    for step in (-6, -4, -2, 0, 2, 4, 6, 10):
        k = mid + step > 0
        p_k = prob_over(mu, r, mid + step)[k]
        print(f"  middle {step:+3d}: {k.sum():6,} matches, model says over {p_k.mean():.1%}, "
              f"actually over {(y > mid + step)[k].mean():.1%}")

    print("\n4. BY LEVEL, SURFACE AND YEAR")
    print(f"{'':22s}{'matches':>8s}{'real avg':>10s}{'model avg':>10s}{'log score v simple':>20s}{'noise':>8s}"
          f"{'over middle: model / real':>28s}")
    pm = prob_over(mu, r, mid)
    slam = np.where(test["level"] == "Grand Slam", " bo" + test["best_of"].astype(int).astype(str), "")
    for g in (test["level"] + slam, test["surface"], test["date"].dt.year.astype(str)):
        for name in sorted(g.unique()):
            k = (g == name).to_numpy()
            print(f"{name:22s}{k.sum():8,}{y[k].mean():10.2f}{mu[k].mean():10.2f}{d[k].mean():+20.4f}"
                  f"{noise(d[k]):8.4f}{pm[k].mean():18.1%} / {(y > mid)[k].mean():.1%}")

    q = r / (r + mu)
    low, high = nbinom.ppf(0.1, r, q), nbinom.ppf(0.9, r, q)
    expect = (nbinom.cdf(high, r, q) - nbinom.cdf(low - 1, r, q)).mean()
    print(f"\nThe model's 'most matches land in here' range should hold {expect:.1%} of matches. "
          f"It held {((y >= low) & (y <= high)).mean():.1%}. Typical width: {np.median(high - low):.0f} aces.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(MODEL_FILE, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\nWeights: " + ", ".join(f"{k} {v:+.2f}" for k, v in full["mean"].items()))
    print("Saved outputs/aces_model.json (price_aces.py uses it).")


if __name__ == "__main__":
    main()
