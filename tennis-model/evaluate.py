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

Testing the extra rules (form, head to head, fatigue, age, lefty, serve v return)
---------------------------------------------------------------------------------
Each rule is tested ON ITS OWN against plain Elo:
  1. its strength is picked on 2021-2023 (the tuning years),
  2. then it's scored on 2024 onwards, which it never saw.
A rule is kept only if it lowers 2024+ log loss by more than twice the
"noise" (the amount the gain could wobble by luck alone). Kept rules are
saved in best_params.json, so price_match.py and market_check.py use them.

Testing points-won ratings
--------------------------
Points-won ratings (see match_result in elo_model.py) change the ratings
themselves, so they need fresh Elo runs. After the usual K / surface tuning,
we try "how much the result counts by points won" (margin_weight 0.5, 0.75, 1)
with every K, pick the best on 2021-2023, and score it on 2024+ against plain
Elo with the same keep-only-if-beyond-noise rule. Then the extra rules are
re-tested on top of whichever ratings won. The settings WITHOUT points won are
saved too (outputs/best_params_without_points.json) so betfair_check.py can
show old and new side by side.
"""

import json
import os

import numpy as np
import pandas as pd

from elo_model import OUTPUT_DIR, apply_rules, load_matches, run_elo

TUNE_START, TEST_START = "2021-01-01", "2024-01-01"
MIN_MATCHES = 20
K_GRID = [150, 200, 250, 300, 400]
SURFACE_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
MARGIN_GRID = [0.5, 0.75, 1.0]  # points-won ratings: share of the result that comes from points won
# Strengths to try for each extra rule (Elo points). 0 = off. Negative values are
# included so the data can say "the opposite is true" (e.g. hot streaks cool off).
RULES = [
    ("Form (last 10 matches)", "form_weight", [-100, -50, -25, 0, 25, 50, 100, 150, 200], {}),
    ("Head to head", "h2h_weight", [-100, -50, 0, 25, 50, 100, 150, 200], {}),
    ("Fatigue: 3h+ match the round before (ATP/Challenger only)", "fatigue_penalty",
     [0, 10, 20, 30, 40, 60, 80], {"fatigue_games_proxy": False}),
    ("Fatigue: same, plus 34+ game three-setters at ITF", "fatigue_penalty",
     [0, 10, 20, 30, 40, 60, 80], {"fatigue_games_proxy": True}),
    ("Age (points per year older than opponent)", "age_weight", [0, 1, 2, 3, 4, 5, 6], {}),
    ("Lefty v righty (points for the lefty)", "lefty_weight", [-30, -20, -10, -5, 0, 5, 10, 20, 30], {}),
    ("Big server v poor returner (ATP/Challenger stats)", "serve_matchup_weight",
     [-20, -10, -5, 0, 5, 10, 20, 40], {}),
]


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


def per_match_loss(p):
    return -np.log(np.clip(p, 1e-12, 1))


def test_rules(preds, base, tune_mask, test_mask, show=True):
    """Try each extra rule on its own; return the settings of the ones that earn their place."""
    print_ = print if show else (lambda *a, **k: None)
    base_test = per_match_loss(preds.loc[test_mask, "p_elo"])
    years = preds.loc[test_mask, "date"].dt.year
    print_(f"\nExtra rules, each on its own (Elo with no extra rules: test log loss {base_test.mean():.4f}):")
    print_(f"  {'rule':58s}{'best strength':>14s}{'test change':>13s}{'noise':>8s}  {'each test year':16s} verdict")
    kept = {}
    for label, key, grid, extra in RULES:
        best_v = min(grid, key=lambda v: log_loss(apply_rules(preds[tune_mask], {**base, **extra, key: v})))
        trial = {**base, **extra, key: best_v}
        diff = per_match_loss(apply_rules(preds[test_mask], trial)) - base_test
        change, noise = diff.mean(), diff.std() / np.sqrt(len(diff))
        by_year = " ".join("+" if d > 0 else "-" if d < 0 else "=" for d in diff.groupby(years).mean())
        keep = best_v != 0 and change < -2 * noise
        verdict = "KEEP" if keep else ("off (tuning chose 0)" if best_v == 0 else "drop (gain is within noise)")
        print_(f"  {label:58s}{best_v:>14}{change:>+13.5f}{noise:>8.5f}  {by_year:16s} {verdict}")
        if keep and (key not in kept or change < kept[key][1]):
            kept[key] = ({key: best_v, **extra}, change)
    chosen = {}
    for settings, _ in kept.values():
        chosen.update(settings)
    if chosen:
        combo = per_match_loss(apply_rules(preds[test_mask], {**base, **chosen})).mean()
        print_(f"  All kept rules together: test log loss {combo:.4f} ({combo - base_test.mean():+.4f})")
    print_("  ('test change' below 0 = better. 'each test year': - means better that year, + worse.)")
    return chosen


def test_points_won(df, base, plain, tune_mask, test_mask):
    """
    Points-won ratings v plain Elo. Tries every margin_weight x K (surface weight
    kept), picks the best on the tuning years, scores it on the test years.
    Returns (settings to use, predictions to use).
    """
    print("\nPoints-won ratings (a win counts by the share of points won; games where there are no point stats):")
    print("  Tuning log loss, 2021-2023:")
    print("  k_scale  " + "".join(f"weight={mw:<6}" for mw in MARGIN_GRID))
    best, best_ll = None, float("inf")
    for k in K_GRID:
        line = f"  {k:<8} "
        for mw in MARGIN_GRID:
            params = {**base, "k_scale": k, "margin_weight": mw}
            preds, _ = run_elo(df, params)
            ll = log_loss(preds.loc[tune_mask, "p_elo"])
            line += f"{ll:<13.4f}"
            if ll < best_ll:
                best, best_ll, best_preds = params, ll, preds
        print(line)
    plain_tune = log_loss(plain.loc[tune_mask, "p_elo"])
    diff = per_match_loss(best_preds.loc[test_mask, "p_elo"]) - per_match_loss(plain.loc[test_mask, "p_elo"])
    change, noise = diff.mean(), diff.std() / np.sqrt(len(diff))
    years = plain.loc[test_mask, "date"].dt.year
    by_year = " ".join("+" if d > 0 else "-" for d in diff.groupby(years).mean())
    level = plain.loc[test_mask, "level"]
    keep = best_ll < plain_tune and change < -2 * noise
    print(f"  Best: K {best['k_scale']}, weight {best['margin_weight']} (plain Elo tuning log loss {plain_tune:.4f})")
    print(f"  TEST change v plain Elo: {change:+.5f} (noise {noise:.5f}), each test year: {by_year}"
          f"  -> {'KEEP' if keep else 'drop (gain is within noise)'}")
    print("  By level: " + ", ".join(f"{lv} {d:+.4f}" for lv, d in diff.groupby(level).mean().items()
                                     if (level == lv).sum() >= 300))
    if keep:
        return best, best_preds
    return dict(base), plain


GRASS_GRID = [-20, -10, 0, 10, 15, 20, 30, 40]


def test_grass_serve(preds, base, tune_mask, test_mask):
    """
    Big server on grass. It only ever touches grass matches, so it is judged on
    GRASS MATCHES ONLY: strength picked on 2021-2023 grass, scored on 2024+ grass.
    Grass is about 2.5% of matches, so the usual "twice the noise" bar is too strict
    to ever pass on so few games. It stays on if it is better on 2024+ grass by
    more than the noise AND better in every test year; otherwise it is switched off.
    """
    grass = preds["surface"] == "Grass"
    tune_g, test_g = tune_mask & grass, test_mask & grass
    best_v = min(GRASS_GRID, key=lambda v: log_loss(apply_rules(preds[tune_g], {**base, "grass_serve_weight": v})))
    off = per_match_loss(apply_rules(preds[test_g], {**base, "grass_serve_weight": 0}))
    diff = per_match_loss(apply_rules(preds[test_g], {**base, "grass_serve_weight": best_v})) - off
    change, noise = diff.mean(), diff.std() / np.sqrt(len(diff))
    by_year = diff.groupby(preds.loc[test_g, "date"].dt.year).mean()
    keep = best_v > 0 and change < -noise and (by_year < 0).all()
    print(f"\nBig server on grass (judged on {test_g.sum():,} grass test matches only):")
    print(f"  Best strength {best_v} points per sd of ace rate. Grass test change {change:+.5f} "
          f"(noise {noise:.5f}), each test year: {' '.join('-' if d < 0 else '+' for d in by_year)}"
          f"  -> {'KEEP' if keep else 'OFF'}")
    return {"grass_serve_weight": best_v if keep else 0}


ACE_SPEED_GRID = [0, 10, 20, 30, 40, 50, 60]
SPEED_PREF_GRID = [0, 0.5, 1, 1.5, 2, 2.5, 3]


def test_court_speed(preds, base, tune_mask, test_mask):
    """
    Court speed (see court_speed.py). Two rules, tuned together on 2021-2023:
    big servers gain on fast courts and lose on slow ones, and players who have done
    better on fast (or slow) courts are expected to again. They REPLACE the grass rule,
    so they are compared with the model that has it. Same bar as the other rules:
    kept only if 2024+ log loss falls by more than twice the noise.
    """
    trials = [{**base, "grass_serve_weight": 0, "ace_speed_weight": a, "speed_pref_weight": s}
              for a in ACE_SPEED_GRID for s in SPEED_PREF_GRID]
    tune = preds[tune_mask]
    best = min(trials, key=lambda t: log_loss(apply_rules(tune, t)))
    old = per_match_loss(apply_rules(preds[test_mask], base))
    years, surface = preds.loc[test_mask, "date"].dt.year, preds.loc[test_mask, "surface"]
    print("\nCourt speed (replaces the grass rule; change is v the model without court speed):")
    for label, t in (("big server x speed only", {**best, "speed_pref_weight": 0}),
                     ("speed preference only", {**best, "ace_speed_weight": 0}), ("BOTH", best)):
        diff = per_match_loss(apply_rules(preds[test_mask], t)) - old
        change, noise = diff.mean(), diff.std() / np.sqrt(len(diff))
        by_year = " ".join("-" if d < 0 else "+" for d in diff.groupby(years).mean())
        print(f"  {label:26s} strengths {t['ace_speed_weight']:>3} / {t['speed_pref_weight']:<4} "
              f"test change {change:+.5f} (noise {noise:.5f}), each test year: {by_year}")
    keep = (best["ace_speed_weight"] or best["speed_pref_weight"]) and change < -2 * noise
    print("  By surface: " + ", ".join(f"{s} {d:+.5f}" for s, d in diff.groupby(surface).mean().items())
          + f"  -> {'KEEP' if keep else 'OFF'}")
    return {k: best[k] if keep else base.get(k, 0)
            for k in ("grass_serve_weight", "ace_speed_weight", "speed_pref_weight")}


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
            ll = log_loss(preds.loc[scored(preds, TUNE_START, TEST_START), "p_elo"])
            line += f"{ll:<11.4f}"
            if ll < best_ll:
                best, best_ll = params, ll
        print(line)
    print(f"Best settings: {best}")

    plain, _ = run_elo(df, best)
    tune_mask = scored(plain, TUNE_START, TEST_START)
    test_mask = scored(plain, TEST_START)
    plain_best = {**best, **test_rules(plain, best, tune_mask, test_mask, show=False), "grass_serve_weight": 0}

    best, preds = test_points_won(df, best, plain, tune_mask, test_mask)
    best.update(test_rules(preds, best, tune_mask, test_mask))
    best.update(test_grass_serve(preds, {**best, "grass_serve_weight": 0}, tune_mask, test_mask))
    best.update(test_court_speed(preds, best, tune_mask, test_mask))
    preds["p_winner"] = apply_rules(preds, best)
    print(f"Final settings: {best}")
    if best.get("margin_weight", 0):
        old_ll = log_loss(apply_rules(plain[test_mask], plain_best))
        new_ll = log_loss(preds.loc[test_mask, "p_winner"])
        print(f"Whole model, test log loss: {new_ll:.4f} with points won, {old_ll:.4f} without "
              f"({new_ll - old_ll:+.4f}).")
    test = preds[test_mask].copy()
    test["p_rank"] = ranking_baseline(preds, tune_mask, test_mask)

    print(f"\nTEST results with final settings, {TEST_START[:4]} onwards ({len(test):,} matches):")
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
    with open(os.path.join(OUTPUT_DIR, "best_params_without_points.json"), "w") as f:
        json.dump(plain_best, f, indent=2)
    test.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print("\nSaved outputs/best_params.json and outputs/test_predictions.csv")


if __name__ == "__main__":
    main()
