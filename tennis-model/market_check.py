"""
STEP 4: The real test. Is the model better than the BOOKIES?

Beating ATP rankings (evaluate.py) is easy. Beating the betting market is
very hard, and this script measures it honestly.

The odds data
-------------
tennis-data.co.uk publishes free spreadsheets of ATP TOUR results with
closing odds from several bookmakers, including Pinnacle (the sharpest
bookie in the world, whose closing price is the standard yardstick).
Sadly it does NOT cover Challengers or ITF. So this check can only be done
on main-tour matches. It's still the best free way to learn how far your
model is from the market. The gap at Challenger level will be different
(probably smaller, because those markets are softer), but you can only
measure that with odds you log yourself (see tracker.py and README).

How to get the files (do this on your own computer):
    1. Go to http://www.tennis-data.co.uk/alldata.php
    2. Under "ATP", download the 2024 and 2025 (and 2026) results files (.xlsx).
    3. Put them in the "odds" folder next to this script.

Then run:
    python market_check.py

What it reports
---------------
1. Log loss: model vs Pinnacle's margin-free probabilities. If Pinnacle's is
   lower (it almost certainly will be), the market knows more than the model.
2. A pretend betting test: bet $1 every time the model thinks a price has
   more than MIN_EDGE expected value, at the AVERAGE bookie price and at
   Pinnacle's price. Shows number of bets, profit and ROI.
   Treat small samples with great suspicion: a few hundred bets can show
   +10% or -10% purely by luck.
3. A blend test: mix a little of the model into Pinnacle's probability and
   see if the mix has LOWER log loss than Pinnacle alone. If it does, the
   model knows something the market doesn't, even if it loses on its own.
   The mixing weight is always picked on other years and scored on a year
   it never saw, so the result can't flatter itself.
"""

import glob
import os
import re

import numpy as np
import pandas as pd

from betting_math import remove_margin
from elo_model import HERE, load_matches, load_params, run_elo

ODDS_DIR = os.path.join(HERE, "odds")
MIN_EDGE = 0.03          # only "bet" when model EV is above +3%
MIN_MATCHES = 20         # both players need this many rated matches
TEST_START = "2024-01-01"
BLEND_WEIGHTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]   # share of the model in the mix
BOOTSTRAP_RUNS = 2000


def name_keys_sackmann(full_name):
    """
    tennis-data writes names as 'Surname F.' (e.g. 'De Minaur A.'); Sackmann
    writes 'Alex De Minaur'. We make every possible 'surname + initial' key
    from the Sackmann name so the two can be matched.
    """
    tokens = re.sub(r"[-.']", " ", str(full_name)).lower().split()
    return {" ".join(tokens[i:]) + " " + tokens[0][0] for i in range(1, len(tokens))}


def name_key_tennis_data(name):
    tokens = re.sub(r"[-.']", " ", str(name)).lower().split()
    if len(tokens) < 2:
        return None
    # The initial(s) come last; the surname is everything before them.
    initials = [t for t in tokens if len(t) == 1]
    surname = [t for t in tokens if len(t) > 1]
    if not initials or not surname:
        return None
    return " ".join(surname) + " " + initials[0]


def load_odds():
    files = sorted(glob.glob(os.path.join(ODDS_DIR, "*.xls*")) + glob.glob(os.path.join(ODDS_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"No odds files in {ODDS_DIR}. See the instructions at the top of this file.")
    parts = [pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f) for f in files]
    odds = pd.concat(parts, ignore_index=True)
    odds["Date"] = pd.to_datetime(odds["Date"], dayfirst=True, errors="coerce")
    odds = odds.dropna(subset=["Date", "PSW", "PSL", "AvgW", "AvgL"])
    odds = odds[odds["Comment"].astype(str).str.strip().eq("Completed")]
    odds["wkey"] = odds["Winner"].map(name_key_tennis_data)
    odds["lkey"] = odds["Loser"].map(name_key_tennis_data)
    print(f"Loaded {len(odds):,} completed tour matches with odds from {len(files)} file(s)")
    return odds


def attach_model(odds, preds):
    """Find each odds row's match in our predictions (same two players, same tournament week)."""
    tour = preds[preds["level"].isin(["ATP tour", "Masters", "Grand Slam", "Tour finals"])]
    index = {}
    for i, r in tour.iterrows():
        for wk in name_keys_sackmann(r["winner_name"]):
            for lk in name_keys_sackmann(r["loser_name"]):
                index.setdefault((wk, lk), []).append(i)

    model_p, model_rows = [], []
    for r in odds.itertuples():
        best = None
        for i in index.get((r.wkey, r.lkey), []):
            days = (r.Date - tour.at[i, "date"]).days
            if -3 <= days <= 21:  # match played during that tournament
                best = i
        model_p.append(tour.at[best, "p_winner"] if best is not None else np.nan)
        model_rows.append(best)
    odds = odds.copy()
    odds["p_model"] = model_p
    odds["pred_row"] = model_rows
    found = odds["p_model"].notna()
    print(f"Matched {found.sum():,} of {len(odds):,} odds rows to model predictions ({found.mean():.0%})")
    return odds[found]


def clip(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def logit(p):
    p = clip(p)
    return np.log(p / (1 - p))


def blend(p_pin, p_model, w, method):
    """
    Mix the two probabilities: w is the model's share (0 = pure Pinnacle).
      linear:   (1 - w) * Pinnacle + w * model
      log-odds: the same mix, but done on the log-odds scale, which lets a
                confident source pull harder near 0% and 100%.
    """
    if method == "linear":
        return clip((1 - w) * p_pin + w * p_model)
    z = (1 - w) * logit(p_pin) + w * logit(p_model)
    return clip(1 / (1 + np.exp(-z)))


def per_match_loss(p):
    """Every row is from the winner's side, so the loss is -log(p the winner had)."""
    return -np.log(clip(p))


def bootstrap_interval(diff, runs=BOOTSTRAP_RUNS, seed=1):
    """95% range for the average of diff, by re-drawing the matches at random many times."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(runs, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def blend_test(odds):
    """
    Does mixing the model into Pinnacle beat Pinnacle alone?

    Fair test ("leave one year out"): for each year, the best weight is picked
    using only the OTHER years, then scored on that year. With 2024 and 2025
    that means: pick on 2024, check on 2025, and pick on 2025, check on 2024.
    """
    years = odds["Date"].dt.year.to_numpy()
    p_pin = odds["p_pinnacle"].to_numpy()
    p_model = odds["p_model"].to_numpy()
    loss_pin = per_match_loss(p_pin)
    methods = ["linear", "log-odds"]
    year_list = sorted(set(years))

    print("\n" + "=" * 70)
    print("BLEND TEST: Pinnacle mixed with a bit of the model")
    print("=" * 70)
    print("Numbers are log loss MINUS Pinnacle's log loss, in thousandths.")
    print("Negative = the mix beat Pinnacle. Positive = the mix was worse.")

    loss = {m: {w: per_match_loss(blend(p_pin, p_model, w, m)) for w in BLEND_WEIGHTS} for m in methods}
    header = "model share " + "".join(f"{m + ' ' + str(y):>16}" for m in methods for y in year_list)
    print("\n" + header)
    for w in BLEND_WEIGHTS:
        cells = []
        for m in methods:
            for y in year_list:
                mask = years == y
                cells.append(1000 * (loss[m][w][mask].mean() - loss_pin[mask].mean()))
        print(f"{w:>10.0%}  " + "".join(f"{c:>+16.2f}" for c in cells))
    for y in year_list:
        print(f"  {y}: {int((years == y).sum()):,} matches, Pinnacle log loss {loss_pin[years == y].mean():.4f}")

    if len(year_list) < 2:
        print("\nOnly one year of odds, so the weight can't be picked on a separate year.")
        print("Add another year's odds file to the odds folder for the fair test.")
        return

    print("\nFAIR TEST: weight picked on the other year(s), scored on the year shown")
    verdicts = {}
    for m in methods:
        out_of_sample = np.empty(len(odds))
        print(f"\n  {m} mix:")
        for y in year_list:
            pick = years != y
            best_w = min(BLEND_WEIGHTS, key=lambda w: loss[m][w][pick].mean())
            mask = years == y
            out_of_sample[mask] = loss[m][best_w][mask]
            d = loss[m][best_w][mask] - loss_pin[mask]
            lo, hi = bootstrap_interval(d)
            print(f"    {y}: picked model share {best_w:.0%} -> {1000 * d.mean():+.2f} "
                  f"(95% range {1000 * lo:+.2f} to {1000 * hi:+.2f})")
        d = out_of_sample - loss_pin
        lo, hi = bootstrap_interval(d)
        verdicts[m] = (d.mean(), lo, hi)
        print(f"    All years together: {1000 * d.mean():+.2f} (95% range {1000 * lo:+.2f} to {1000 * hi:+.2f})")

    print("\nWHAT IT MEANS")
    for m, (mean, lo, hi) in verdicts.items():
        if hi < 0:
            msg = "HELPS. The mix beat Pinnacle on years it never saw, by more than luck explains."
        elif lo > 0:
            msg = "HURTS. Adding the model made Pinnacle worse."
        else:
            msg = "CAN'T TELL. The difference is within what luck alone produces."
        print(f"  {m:>8} mix: {msg}")
    print("  If a mix HELPS, the model holds some information the market doesn't,")
    print("  and the best weight above is roughly how much to trust it vs Pinnacle.")
    print("  If not, the model adds nothing Pinnacle doesn't already know (yet).")


def main():
    params = load_params()
    preds, _ = run_elo(load_matches(), params)
    odds = attach_model(load_odds(), preds)

    experienced = (preds.loc[odds["pred_row"], "winner_matches_before"].to_numpy() >= MIN_MATCHES) & \
                  (preds.loc[odds["pred_row"], "loser_matches_before"].to_numpy() >= MIN_MATCHES)
    odds = odds[experienced & (odds["Date"] >= TEST_START)]
    if odds.empty:
        raise SystemExit("No matched matches in the test period. Download 2024+ odds files.")

    # Pinnacle's honest opinion: remove its margin.
    odds["p_pinnacle"] = [remove_margin(w, l)[0] for w, l in zip(odds["PSW"], odds["PSL"])]
    ll_model = -np.log(odds["p_model"]).mean()
    ll_pin = -np.log(odds["p_pinnacle"]).mean()
    print(f"\nLog loss on {len(odds):,} tour matches from {TEST_START[:4]} (lower is better):")
    print(f"  Your model:            {ll_model:.4f}")
    print(f"  Pinnacle (no margin):  {ll_pin:.4f}")
    print("  " + ("The market is sharper than the model. Expected at this stage."
                  if ll_pin < ll_model else "The model beat Pinnacle?! Double-check for a bug before celebrating."))

    # Pretend betting: look at BOTH sides of every match.
    for label, wcol, lcol in [("average bookie price", "AvgW", "AvgL"), ("Pinnacle price", "PSW", "PSL")]:
        stakes, profit = 0, 0.0
        for r in odds.itertuples():
            for p, price, won in ((r.p_model, getattr(r, wcol), True), (1 - r.p_model, getattr(r, lcol), False)):
                if p * price - 1 > MIN_EDGE:
                    stakes += 1
                    profit += (price - 1) if won else -1
        roi = profit / stakes if stakes else 0
        print(f"\nPretend $1 bets at the {label} when model EV > {MIN_EDGE:.0%}:")
        print(f"  {stakes:,} bets, profit ${profit:,.2f}, ROI {roi:+.1%}")
    print("\nIf ROI is negative: normal. The model's 'edges' are mostly the model being wrong.")
    print("Each improvement you make, re-run this and see if the gap to Pinnacle shrinks.")

    blend_test(odds)


if __name__ == "__main__":
    main()
