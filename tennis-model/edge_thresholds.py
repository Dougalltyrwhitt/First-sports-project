"""
What if you only bet when the model sees a BIG edge?

Reads outputs/betfair_check.csv (made by betfair_check.py) and replays the
pretend $1 back bets at Betfair's last pre-match price, for several minimum
edges (3%, 5%, 10%, 15%, 20% expected value after 5% commission), split by level.

Run (after betfair_check.py):
    python edge_thresholds.py

How to read it: if ROI gets BETTER as the threshold rises, the model's big
edges are real. If it gets WORSE, big disagreements mostly mean the model is
missing something the market knows (injury, stale rating, wrong player).
The "95% range" shows how far luck alone could move the ROI.
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "outputs", "betfair_check.csv")
THRESHOLDS = [0.03, 0.05, 0.10, 0.15, 0.20]
COMMISSION = 0.05


def bets(t, edge):
    """Every bet the model would make at this minimum edge: (level, profit per $1)."""
    rows = []
    for r in t.itertuples():
        a_won = str(r.a_won).strip().lower() in ("true", "1")
        for p, price, won in ((r.p_model_a, r.ltp_a, a_won), (1 - r.p_model_a, r.ltp_b, not a_won)):
            net = 1 + (price - 1) * (1 - COMMISSION)
            if p * net - 1 > edge:
                rows.append((r.level, (net - 1) if won else -1.0))
    return pd.DataFrame(rows, columns=["level", "profit"])


def roi_range(profit, runs=2000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(profit), size=(runs, len(profit)))
    return np.percentile(profit[idx].mean(axis=1), [2.5, 97.5])


def main():
    if not os.path.exists(CSV):
        raise SystemExit("No outputs/betfair_check.csv yet. Run python betfair_check.py first.")
    t = pd.read_csv(CSV)
    print(f"{len(t):,} matches from betfair_check.py\n")
    levels = ["All levels"] + list(t["level"].value_counts().index)
    for edge in THRESHOLDS:
        b = bets(t, edge)
        print(f"Bet when model EV > {edge:.0%}:")
        for lv in levels:
            g = b if lv == "All levels" else b[b["level"] == lv]
            if len(g) == 0:
                continue
            p = g["profit"].to_numpy()
            line = f"  {lv:30s} {len(g):6,} bets   profit ${p.sum():9,.2f}   ROI {p.mean():+7.1%}"
            if len(g) >= 20:
                lo, hi = roi_range(p)
                line += f"   (95% range {lo:+.0%} to {hi:+.0%})"
            else:
                line += "   (too few bets to judge)"
            print(line)
        print()
    print("If the 95% range includes 0%, that result could easily be luck.")
    print("Backing prices at the very last traded price is optimistic: you won't always get it.")


if __name__ == "__main__":
    main()
