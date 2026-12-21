# Curved age rule test (Dec 2026)

Run from the tennis-model-points-won folder (needs data/): `python experiments/age_curve/run_base.py`
(builds preds.pkl with the final ratings: K 300, surface 0.25, points won 1), then `curve.py`
(grid search on 2021-23) and `curve2.py` (scores on 2024+, plus a free one-value-per-age curve).
Adjust the preds.pkl paths if you move things.

Result: no curve beat the straight 4-points-a-year rule beyond noise.
- Best curve (flat-ish 31-33, steeper after 34): -0.00004 test log loss v straight line, noise 0.00002 (below the 2x bar).
- Free per-age curve fitted on 2021-23: +0.00001 on test (worse).
- The age rule itself is worth -0.00143 over no age rule, so a curve would add under 3% of that.
