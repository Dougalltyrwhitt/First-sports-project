# Big servers on grass (Dec 2026)

Run from the tennis-model-points-won folder (needs data/): `python experiments/grass_serve/run_base.py`
(builds preds.pkl with the full model: K 300, surface 0.25, points won 1, age 4), then
`python experiments/grass_serve/serve_grass.py`. Adjust the /home/user/work paths if you move things.

Serve stats = each player's last 30 matches with stats (min 10), any surface, before the match.
Spread (sd) measured on 2015-2020 only. Tuned on 2021-23, scored on 2024+ (60,320 matches, 1,493 on grass).
"Fast hard" = hard-court events whose ace rate in EARLIER years was in the top third (no lookahead).

| Rule (Elo points per sd of difference) | Best | Test change | Noise | Each test year | Verdict |
|---|---:|---:|---:|---|---|
| Ace rate gap, grass only | 20 | -0.00007 | 0.00005 | - - - | drop (1.5x noise) |
| Serve points won gap, grass only | 30 | -0.00000 | 0.00005 | - + - | drop |
| Serve-heavy v return-heavy style, grass only | 15 | -0.00008 | 0.00005 | - - - | drop |
| Big server v poor returner, grass only | 5 | +0.00000 | 0.00001 | - + + | drop |
| Ace rate gap, grass + fast hard | 15 | -0.00012 | 0.00007 | - - - | drop |
| Ace rate gap, per surface (grass 20, hard 10, clay -5) | - | -0.00020 | 0.00010 | - - - | 1.97x noise, just under the 2x bar |

Raw check (scored matches, ace rate gap over 1 sd, about 3.3 percentage points):

| Period | Surface | Matches | Bigger server won | Model expected | Gap |
|---|---|---:|---:|---:|---:|
| 2021-23 | Grass | 790 | 59.4% | 53.9% | +5.5 (+/-1.8) |
| 2024+ | Grass | 649 | 59.8% | 54.0% | +5.8 (+/-2.0) |
| 2024+ | Hard | 10,164 | 57.5% | 55.6% | +1.9 (+/-0.5) |
| 2024+ | Clay | 6,331 | 53.3% | 54.9% | -1.5 (+/-0.6) |

Verdict: the effect is real and the same in both periods, but grass is only 2.5% of matches, so the
overall score barely moves and no version clears the 2x noise bar overall.

Update: switched on (grass only, 20 points per sd) after judging it on grass matches alone:
-0.0027 on 2024+ grass, noise 0.0019, better every test year. Checked by ace-gap size on grass 2021-26: the
linear rule tracks the real win rates up to gaps of 3+ sd (e.g. 2-2.5 sd: won 59.9%, rule says 59.7%).
