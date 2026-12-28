# Automatic logging

`auto_log.py` logs matches, closing odds and results for all three models, so you don't type anything in.

## Set up (once)

1. Get a free key at https://prop-line.com. You enter an email, no card.
2. In Terminal:

```
cd ~/Documents/tennis-model/tennis-model
source venv/bin/activate
pip install -r requirements.txt
python aces_evaluate.py          # skip if you've already run it
python games_evaluate.py         # same
python auto_log.py --setup       # paste the key here
python auto_log.py --check       # shows what the key can see
```

The key is saved in your home folder (`~/.propline_key`), not in the project. Don't put it in GitHub or a chat.

## Every day

```
python auto_log.py               # leave this window open
python auto_log.py --bets        # in a second window: paper bets on matches that haven't started
python auto_log.py --report      # how the models are doing
python auto_log.py --test-alert  # check the Mac pop-up works
```

Each new paper bet is printed when it's found, with a pop-up. It's judged once, when the match is logged, so check the
price is still at least the "or better" number. They're paper bets: none of the models has a proven edge yet.

Keep the Mac plugged in with the lid open. Stopping and restarting is safe.

## What gets logged

| | Match winner | Total aces |
|---|---|---|
| File | `tracking/auto_matches.csv` | `tracking/auto_aces.csv` |
| Matches | ATP, Challenger and men's United Cup singles | Same, when a bookie has a total aces line |
| Price taken | Best of the Australian bookies in the feed, about 24 hours out | Each bookie's main line, when first seen inside 26 hours |
| Would it be a bet? | EV over 10%, both 33 or under, 30+ rated matches, no Slams or Masters, bookie pays at least Betfair's price, not 3+ behind head to head | EV over 3%, model and bookie within 10 points, 10+ matches with ace stats each |
| Closing price | Betfair, and Pinnacle as backup | Same bookie's last line |
| Result | From the results data | From the results data |

**Total games** (paper only) goes in `tracking/auto_games.csv`, for the same matches:

- Each Australian bookie's main line is logged about 24, 6 and 2 hours out (18-26, 4-7 and 1-2.5), so the report can
  compare CLV by when you bet. A window is missed if the Mac is asleep for all of it.
- Would it be a bet? EV over 3%, model and bookie within 10 points, 10+ matches with serve stats each.
- Pinnacle's line is logged too. You can't bet there from Australia, so it never triggers a pop-up. It shows whether the
  model is any good even if few Australian bookies post lines.
- Closing price and results work as for aces. Landing exactly on a whole-number line is money back.

Every match is logged, bet or not. Retirements are marked `void`. Look at the files freely, but don't save over them
while it's running.

If the aces line moved, the report works out what the closing line says about the line you took, so CLV stays fair.

## Limits

- **It can only see prices while the Mac is awake.** The report only counts a closing price caught 90 minutes or less
  before the start, and says how many it caught.
- **Sportsbet and PointsBet aren't in the feed.** Aces lines come from whichever bookies post them, probably American.
  That tests whether the model beats a bookie's line, not whether Sportsbet's line is beatable. Keep using
  `price_aces.py --log` for Sportsbet lines you want to test.
- **Betfair prices don't have commission taken off.**
- **Names it isn't sure of are skipped**, and listed in `tracking/auto_skipped.csv`. To fix one, make
  `tracking/auto_names.csv` like this. New tournaments need only a surface:

```
feed_name,data_name
Some Player,His Name In The Data
Brand New Challenger,hard
```

The United Cup is played in two cities, but the results data treats it as one event, so both get the same court speed.
