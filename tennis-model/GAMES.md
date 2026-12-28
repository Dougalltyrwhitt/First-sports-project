# Total games model

Predicts how many games a match will last, and the chance of over or under any line. It's separate from the
match winner and aces models and changes nothing in them. `auto_log.py` logs it as **paper bets only**.

```
python games_evaluate.py     # tests the model (about a minute), saves outputs/games_model.json
python count_markets.py      # counts the market types in the Betfair file, and how usable total games is
python games_market_check.py   # model v Betfair's prices, from the file count_markets.py saves
```

## How it works

It estimates two things: how strong serving will be in this match (players' serve and return ratings, the court,
earlier rounds here) and how big the gap between the players is (mostly Elo). Then it works out the exact chance of
every match length from the rules of tennis: points make games, games make sets, sets make the match. `games_model.py`
explains each step.

## Results

Fitted on 30,378 ATP tour, Slam and Challenger matches from 2021-2023, tested on 30,835 from January 2024 to
1 June 2026. Retirements are left out. Lower is better, and a coin flip scores 0.6931 on over/under.

| Model can see | Log score | Over/under log loss | Average miss (games) |
|---|---:|---:|---:|
| Surface average only | 3.0573 | 0.6927 | 5.03 |
| Simple averages (each player's last 20 matches) | 3.0537 | 0.6911 | 5.02 |
| Gap between the players | 3.0464 | 0.6858 | 4.96 |
| + serve and return | 3.0339 | 0.6823 | 4.95 |
| + court | 3.0325 | 0.6823 | 4.95 |
| + earlier rounds of this event (full model) | **3.0315** | **0.6820** | **4.95** |

**The chances are accurate** (line set where the surface average says 50/50):

| Model says | Matches | It said (average) | Actually won |
|---|---:|---:|---:|
| 50-55% | 19,754 | 52.1% | 52.4% |
| 55-60% | 6,822 | 57.0% | 57.9% |
| 60-65% | 2,330 | 62.1% | 60.3% |
| 65-70% | 915 | 67.2% | 65.9% |
| 70%+ | 1,014 | 76.9% | 75.0% |

**But total games is hard to call.** For about two matches in three the model says 50-55%, close to a coin flip.
Whether a match goes two sets or three moves the total a lot, and that's mostly luck.

Checked for hidden mistakes: the paper calculation agrees with matches simulated point by point; deleting everything
after June 2024 leaves earlier inputs identical; changing a match's own score doesn't move its own inputs.

## Against Betfair's price near the start

`games_market_check.py`, on 3,057 ATP matches, 31 December 2024 to 23 May 2026, one line per match, using the last
trades before the start (Challenger total games never traded in this file).

| | Last 12 hours (3,057 matches) | Last hour (2,124) |
|---|---:|---:|
| Betfair log loss | 0.6909 | 0.6886 |
| Model log loss | 0.6881 | 0.6827 |
| Model minus Betfair | -0.0029, noise 0.0024 | -0.0058, noise 0.0030 |
| Always under, after commission | +2.9%, noise 1.8% | +3.3%, noise 2.2% |
| Model's bets, EV over 3% | +6.1%, noise 2.2% | +9.1%, noise 2.7% |
| ...only where that side really traded | +4.5%, noise 3.2% | +7.4%, noise 4.1% |

"Noise" is one standard error; a 95% range is about twice as wide each way.

CLV by when you bet, EV over 3%, against the last trade in the final hour (95% ranges):

| Bet placed | Bets | Before commission | After 5% commission | Fake models, after |
|---|---:|---:|---:|---:|
| About 24h out | 178 | -0.4% (-1.3 to +0.4) | -3.1% (-3.9 to -2.2) | -3.0% |
| About 6h out | 482 | +0.2% (-0.2 to +0.7) | -2.4% (-2.9 to -2.0) | -2.8% |
| About 2h out | 566 | +0.2% (-0.2 to +0.6) | -2.4% (-2.8 to -2.1) | -2.8% |

**Promising, not proven.** The model is about as accurate as these prices, and mixing it in helps a little. But:

- CLV after commission was negative at every time. 6h and 2h out were slightly better than fake models, 24h wasn't.
- Part of the profit is just that overs were too short; betting every under made money too.
- It's mostly best-of-5 matches and 2025. In 2026, bets on a side that really traded returned -1.2% (noise 5.2%).
- The file has no amounts. Many of these prices could have been for a few dollars, and may not have been available.
- A bookie's line isn't Betfair's thin market, so this says nothing direct about bookies.

## What this does NOT show

- **Whether it beats a bookie.** There are no bookie total games odds here. A bookie's line already allows for the gap
  between the players, so the bar is higher than the simple averages above.
- **Best-of-5 matches ran longer than the model said** (37.2 games v 36.5; over won 53.5% at its middle line), so be
  careful with unders there.
- Retirement rules differ between bookies. These chances assume the match is finished.
- ITF matches aren't fitted or tested.
