# Total aces model

Predicts how many aces both players will hit between them, and turns that into over/under chances for a
bookie's line. It's separate from the match-winner model and changes nothing in it.

## How to use it

```
pip install -r requirements.txt      # adds scipy
python aces_evaluate.py              # run once: tests the model and saves outputs/aces_model.json
python price_aces.py "Player One" "Player Two" hard --tournament "Brisbane"
python price_aces.py "Player One" "Player Two" hard --tournament "Brisbane" --line 22.5 --odds 1.87 1.87 --bookie Sportsbet --log
```

- `--odds` is over first, then under.
- Use `--best-of 5` for men's Grand Slam main draws.
- `--log` saves the line to `tracking/ace_bets.csv`, whether or not it's a bet. Fill in the closing line and odds
  and `total_aces` afterwards.

## What it looks at

| Part | What it means |
|------|---------------|
| Server | Aces each player hits compared with an average player, recent matches counting most, adjusted for opponent and court |
| Returner | Aces each player lets opponents hit, adjusted the same way |
| Surface and court speed | The tournament's speed from earlier events (`court_speed.py`) |
| Earlier rounds | Whether this event is running above or below expectations so far |
| Match length | Best of 3 or 5, how close the match should be, how well both players hold serve |

Weather isn't included. The data has no match dates and doesn't say indoor or outdoor.

## Results

Fitted on 30,400 ATP tour, Slam and Challenger matches from 2021-2023, tested on 30,855 from January 2024 to
1 June 2026. Retirements are left out. "Log score" judges the whole spread of outcomes; lower is better.

| Model can see | Log score | Average miss (aces) |
|---------------|----------:|--------------------:|
| Surface average only | 3.058 | 4.61 |
| Simple averages (each player's last 20 matches) | 2.901 | 3.92 |
| Server | 2.892 | 3.90 |
| + returner | 2.842 | 3.70 |
| + court speed | 2.813 | 3.59 |
| + earlier rounds of this event | 2.796 | 3.54 |
| + match length (full model) | **2.794** | **3.52** |

The returner and the court add the most beyond a player's own ace average. Full model v simple averages:
-0.107, noise 0.003, and better in every year, on every surface and at every level.

**Over/under chances are accurate.** With the line set where simple averages say 50/50:

| Model says | Matches | It said (average) | Actually won |
|------------|--------:|------------------:|-------------:|
| 50-55% | 6,147 | 52.5% | 52.0% |
| 55-60% | 5,869 | 57.5% | 57.7% |
| 60-65% | 5,138 | 62.4% | 63.0% |
| 65-70% | 4,393 | 67.4% | 66.6% |
| 70%+ | 9,308 | 78.1% | 77.2% |

Checked for hidden mistakes: deleting everything after June 2024 leaves all earlier predictions' inputs identical,
changing a match's own aces doesn't move its inputs, and `price_aces.py` gives the same average as the test code.

## What this does NOT show

- **It doesn't show an edge over bookies.** There are no old ace odds here. The comparison above is with simple
  averages, and a bookie's line is probably better than that. Only logged lines can answer it.
- **Best-of-5 Slam matches ran about 0.9 aces above the model** in 2024-26 (19.5 v 18.6). It was about right in
  2021-23, so this may be luck, but be careful with unders there.
- **One match is still very hard to call.** The typical miss is 3.5 aces, and most matches land somewhere in a range
  about 11 aces wide.
- **Retirement rules differ between bookies.** These chances assume the match is finished.
- ITF matches aren't fitted or tested. Their ace stats only help rate the players.
