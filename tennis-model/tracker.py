"""
STEP 6: Paper-trading tracker. Are you actually beating the market?

Open tracking/paper_bets.csv in Excel/Google Sheets. Each row is a match you
priced (price_match.py --log adds rows, or type them in yourself). After
the match, fill in:
    closing_odds_a, closing_odds_b  - the odds just before the match started
    winner                          - A, B, or void (e.g. walkover, or
                                      retirement if your bookie voids those)

Then run:
    python tracker.py

What it measures, and why
-------------------------
PROFIT / ROI: what you'd have made. The noisiest measure. With 100 bets at
  ~2.00 odds, luck alone easily swings ROI by +/-20%. Don't trust it until
  you have several hundred bets.

CLV (closing line value): did you get a better price than the closing price?
  If you bet at 2.10 and the fair closing price was 1.95, you "beat the
  close" by 2.10 / 1.95 - 1 = +7.7%. Prices move towards the truth as
  sharp money comes in, so consistently beating the close is the best early
  sign of a real edge, long before profit becomes trustworthy.
  (Lower-tier tennis closing lines are less sharp than main-tour ones, so
  treat CLV as a strong hint, not proof.)

MODEL vs MARKET log loss: on every match you logged, bet or not, whose
  probabilities were closer to reality, your model's or the bookie's
  (margin removed)? Lower is better.
"""

import os

import numpy as np
import pandas as pd

from betting_math import remove_margin

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "tracking", "paper_bets.csv")


def main():
    if not os.path.exists(LOG_FILE):
        raise SystemExit(f"No {LOG_FILE} yet. Log some matches with price_match.py --log.")
    log = pd.read_csv(LOG_FILE)
    log["winner"] = log["winner"].astype(str).str.strip().str.upper()
    settled = log[log["winner"].isin(["A", "B"])].copy()
    print(f"{len(log)} matches logged, {len(settled)} settled, "
          f"{(log['winner'] == 'VOID').sum()} void, {len(log) - len(settled) - (log['winner'] == 'VOID').sum()} pending")
    if settled.empty:
        return

    # --- Model vs market (every settled match, bet or not) --------------
    settled["p_market_a"] = [remove_margin(x, y)[0] for x, y in zip(settled["odds_a"], settled["odds_b"])]
    a_won = settled["winner"] == "A"
    p_model_win = np.where(a_won, settled["model_p_a"], 1 - settled["model_p_a"])
    p_market_win = np.where(a_won, settled["p_market_a"], 1 - settled["p_market_a"])
    print("\nLog loss on settled matches (lower is better):")
    print(f"  Model:  {-np.log(p_model_win).mean():.4f}")
    print(f"  Market: {-np.log(p_market_win).mean():.4f}  (the prices you logged, margin removed)")

    # --- Paper bets ---------------------------------------------------------
    bets = settled[settled["bet_on"].isin(["A", "B"]) & (settled["stake"] > 0)].copy()
    if bets.empty:
        print("\nNo paper bets settled yet.")
        return
    on_a = bets["bet_on"] == "A"
    bets["odds_taken"] = np.where(on_a, bets["odds_a"], bets["odds_b"])
    bets["won"] = bets["bet_on"] == bets["winner"]
    bets["profit"] = np.where(bets["won"], bets["stake"] * (bets["odds_taken"] - 1), -bets["stake"])
    staked, profit = bets["stake"].sum(), bets["profit"].sum()
    print(f"\nPaper bets: {len(bets)}, won {bets['won'].sum()}, staked ${staked:,.2f}, "
          f"profit ${profit:,.2f}, ROI {profit / staked:+.1%}")

    has_close = bets["closing_odds_a"].notna() & bets["closing_odds_b"].notna()
    if has_close.any():
        c = bets[has_close]
        fair_close_a = np.array([remove_margin(x, y)[0] for x, y in zip(c["closing_odds_a"], c["closing_odds_b"])])
        fair_close = np.where(c["bet_on"] == "A", fair_close_a, 1 - fair_close_a)
        clv = c["odds_taken"] * fair_close - 1  # = odds taken / fair closing odds - 1
        print(f"Closing line value on {len(c)} bets: average {clv.mean():+.1%}, "
              f"beat the close {(clv > 0).mean():.0%} of the time")
    if len(bets) < 300:
        print(f"\nOnly {len(bets)} bets: far too few to judge profit. Watch CLV and keep going.")


if __name__ == "__main__":
    main()
