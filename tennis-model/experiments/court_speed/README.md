# Court speed (Dec 2026)

Exploration scripts behind `court_speed.py` (paths point at a scratch folder; adjust to re-run).
`speed.py` builds the speeds, `test.py` and `test2.py` try rules on top of the full model. The rules that
were kept live in `elo_model.py` and are re-tested by `evaluate.py`.

Weights fitted on 2021-23, scored on 2024+ (60,320 matches). Change is v the model with the grass rule.

| Rule | Test change | Noise | Note |
|---|---:|---:|---|
| Ace edge x court speed | -0.00031 | 0.00012 | kept |
| Same, but every court given its surface average | -0.00010 | 0.00011 | so the individual court matters |
| Player's speed preference | -0.00059 | 0.00014 | kept |
| Same, but surface averages only | -0.00061 | 0.00014 | so this one is really about SURFACE, not the court |
| Favourite's edge shrinks on fast courts | +0.00005 | 0.00005 | dropped |
| Both kept rules | -0.00080 | 0.00017 | -0.00071 with evaluate.py's simpler version |

Bigger server (court-adjusted ace rate 1+ sd higher), win rate minus what the model expected, 2024+:
hard slow +0.7, mid +2.1, fast +2.9 points; clay slow -1.5, mid -0.8, fast +2.2. The clay pattern was the same in
2021-23 (-1.1, -1.0, +1.2). The hard pattern was not clear then (+1.7, +2.9, +1.8).

Caveat: several versions were looked at on 2024+ before settling on these two, so the true gain may be a bit smaller.

Betfair 2024 (30+ matches each): model minus Betfair's closing price went from +10.9 to +9.6 thousandths of log loss
(12,719 matches; improvement 1.3, 95% range 0.6 to 2.1). Betfair is still clearly sharper.
Bets 24h out, EV over 10%, both 33 or under: CLV after commission -1.1% to -0.6% (248 bets, range -2.3% to +1.2%): not
a proven change.
