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


if __name__ == "__main__":
    main()
