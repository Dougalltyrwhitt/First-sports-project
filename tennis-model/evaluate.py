"""
STEP 3: Is the model any good? Test it honestly.

How we test
-----------
1. Split by TIME, never shuffle (in betting you only ever know the past):
     2015-2020  warm-up: ratings learn, nothing is scored
     2021-2023  tuning: try different settings, keep the best
     2024-2026  test: score the chosen settings on matches they never saw
2. Only score matches where both players already have 20+ rated matches
   (the model knows almost nothing about brand-new players) and that
   weren't retirements.

The scores (lower is better)
----------------------------
LOG LOSS: -log(the probability you gave the player who actually won).
  Give the winner 70%: you score 0.36. Give the winner only 10%: 2.30.
  Confident wrong calls are punished hard, and those are what cost money.
  A coin flip (50/50 every match) scores 0.693.
BRIER SCORE: (1 - probability you gave the winner) squared, averaged.
  Coin flip scores 0.25.

The model is compared with a BASELINE that only uses ATP rankings
("higher ranked player is more likely to win", fitted on the tuning years).
Beating rankings is the minimum. Beating the BOOKIE is the real test, and
that's market_check.py.
"""

import json
import os

import numpy as np
import pandas as pd

from elo_model import OUTPUT_DIR, load_matches, run_elo

TUNE_START, TEST_START = "2021-01-01", "2024-01-01"
MIN_MATCHES = 20
K_GRID = [150, 200, 250, 300, 400]
SURFACE_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def log_loss(p_winner):
    return -np.log(np.clip(p_winner, 1e-12, 1)).mean()


def brier(p_winner):
    return ((1 - p_winner) ** 2).mean()


def scored(preds, start, end=None):
    """Rows we score: in the date window, experienced players, no retirement."""
    m = ((preds["date"] >= start) & ~preds["retired"]
         & (preds["winner_matches_before"] >= MIN_MATCHES)
         & (preds["loser_matches_before"] >= MIN_MATCHES))
    if end is not None:
        m &= preds["date"] < end
    return m


def ranking_baseline(df, tune_mask, test_mask):
    """
    P(winner) = 1 / (1 + exp(-b * (log(loser_rank) - log(winner_rank)))).
    The one number b is fitted on the tuning years by trying values.
    Unranked players are treated as rank 2000.
    """
    gap = np.log(df["loser_rank"].fillna(2000)) - np.log(df["winner_rank"].fillna(2000))
    best_b = min(np.arange(0.05, 1.5, 0.01), key=lambda b: log_loss(1 / (1 + np.exp(-b * gap[tune_mask]))))
    return 1 / (1 + np.exp(-best_b * gap[test_mask]))


def main():
    df = load_matches()

    print("\nTuning on 2021-2023 (log loss, lower is better):")
    print("  k_scale  " + "".join(f"surf={w:<6}" for w in SURFACE_GRID))
    best, best_ll = None, float("inf")
    for k in K_GRID:
        line = f"  {k:<8} "
        for w in SURFACE_GRID:
            params = {"k_scale": k, "surface_weight": w}
            preds, _ = run_elo(df, params)
            ll = log_loss(preds.loc[scored(preds, TUNE_START, TEST_START), "p_winner"])
            line += f"{ll:<11.4f}"
            if ll < best_ll:
                best, best_ll = params, ll
        print(line)
    print(f"Best settings: {best}")

    preds, _ = run_elo(df, best)
    tune_mask = scored(preds, TUNE_START, TEST_START)
    test_mask = scored(preds, TEST_START)
    test = preds[test_mask].copy()
    test["p_rank"] = ranking_baseline(preds, tune_mask, test_mask)

    print(f"\nTEST results, {TEST_START[:4]} onwards ({len(test):,} matches):")
    print(f"  {'level':14s}{'matches':>9s}{'Elo logloss':>13s}{'rank logloss':>14s}{'Elo Brier':>11s}{'Elo picks right':>17s}")
    groups = [("ALL", test)] + list(test.groupby("level"))
    for name, g in groups:
        if len(g) < 300:
            continue
        print(f"  {name:14s}{len(g):9,}{log_loss(g['p_winner']):13.4f}{log_loss(g['p_rank']):14.4f}"
              f"{brier(g['p_winner']):11.4f}{(g['p_winner'] > 0.5).mean():17.1%}")
    print("  (coin flip: log loss 0.693, Brier 0.25)")

    # Calibration: from the favourite's point of view, does 70% happen ~70% of the time?
    fav_p = np.maximum(test["p_winner"], 1 - test["p_winner"])
    fav_won = (test["p_winner"] >= 0.5).astype(int)
    bucket = pd.cut(fav_p, bins=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
    cal = pd.DataFrame({"bucket": bucket, "predicted": fav_p, "won": fav_won}).groupby(
        "bucket", observed=True).agg(matches=("won", "size"), predicted=("predicted", "mean"), actual=("won", "mean"))
    print("\nCalibration (favourite's predicted chance vs how often favourites actually won):")
    print(cal.round(3).to_string())

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "best_params.json"), "w") as f:
        json.dump(best, f, indent=2)
    test.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print("\nSaved outputs/best_params.json and outputs/test_predictions.csv")


if __name__ == "__main__":
    main()
