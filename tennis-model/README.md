# Lower-tier tennis pricing model (starter project)

A beginner-friendly Python project that rates every men's professional tennis
player (ITF M15/M25, Challenger and ATP tour) with a surface-aware Elo model,
turns those ratings into win probabilities, tests them honestly, and gives you
tools to compare them with bookie prices and paper-trade before risking money.

Every script is short and heavily commented. Read them in order: the comments
are the lesson.

There's also a separate **total aces** model (over/under): see [ACES.md](ACES.md).

There's a **total games** model too, still being tested: see [GAMES.md](GAMES.md).

`auto_log.py` logs odds, closing odds and results for all three models by itself: see [AUTO_LOG.md](AUTO_LOG.md).

---

## The honest summary first

- **This model is not sharper than the market yet.** A plain Elo model is a
  solid foundation and clearly beats ATP rankings (results below). But
  published research and practical experience both say plain Elo usually
  falls short of sharp closing prices on the main tour. The question is how
  close it gets at Challenger/ITF level, where markets are softer, and the
  only way to find out is to log real odds (step 6).
- **ITF M15/M25 results stop on 1 June 2026.** `update_results.py` now keeps
  ATP tour, tour qualifying and Challenger results current every day for
  free, but no free source has ITF results. Players who only play ITF events
  keep their June rating, and `price_match.py` warns you when a player's
  newest result is old. See [Keeping data current](#keeping-data-current).
- **Free historical Challenger/ITF odds basically don't exist.** The free
  odds files (tennis-data.co.uk) cover the ATP tour only. For lower tiers you
  build your own odds history by logging prices.
- **Lower-tier tennis has real practical problems.** Low bet limits, accounts
  limited quickly if you win, retirements, and match-fixing (see
  [Risks](#risks-specific-to-lower-tier-tennis)).

---

## Results so far (tested on 2024 to mid-2026, games the model never tuned on)

Tuned on 2021 to 2023, tested on 60,320 matches from 2024 onwards. Both players
needed 20+ previous matches; retirements were excluded. Lower is better for log
loss. A coin flip scores 0.693. These are for the full model (points-won
ratings plus the age rule).

| Level        | Matches | Elo log loss | Before points won | Rankings-only log loss | Elo picks winner |
|--------------|--------:|-------------:|------------------:|-----------------------:|-----------------:|
| All          | 60,320  | 0.592        | 0.595             | 0.637                  | 67.7%            |
| ITF M15      | 15,809  | 0.587        | 0.591             | 0.639                  | 68.6%            |
| ITF M25      | 11,523  | 0.556        | 0.558             | 0.608                  | 71.3%            |
| Challenger   | 22,917  | 0.609        | 0.612             | 0.644                  | 66.2%            |
| ATP tour     | 4,755   | 0.614        | 0.615             | 0.660                  | 65.1%            |

The model is well **calibrated**, if very slightly cautious: when it says a
favourite wins 70-75% of the time, favourites in that group won 73.9%. Best
settings: K scale 300, surface weight 0.25, points-won weight 1, age 4, big server on grass 20.

Checks done for hidden mistakes:
- **No lookahead.** Re-running the model with every result after 1 Jan 2025
  deleted gives identical predictions for every match before that date.
  Each prediction only uses earlier results.
- **No winner leakage.** The data lists the winner first. Picking a random
  side for each match and scoring that gives the same accuracy (67.9%).
- **Data sanity.** No duplicate matches. Walkovers removed. Surface names
  tidied up.

### Points-won ratings (December 2026): the biggest single improvement so far

Plain Elo only learns who won. A 6-1 6-2 thrashing and a 7-6 7-6 scrape where
the winner won fewer points than his opponent count exactly the same. Now each
win counts by **the share of all points the winner won**: 52% of the points
counts like a 0.78 "win", 55% like a 0.96 win, and a win on fewer points than
the opponent counts below 0.5 (so the winner's rating can even dip). When a
match has no point stats, the share of games won is used instead. The idea is
that ~150 points are a far bigger sample of how well each player played than
one win or loss. (`match_result` in `elo_model.py` has the details.)

Which matches have point stats (serve points won, return points won):

| Level | Years with point stats |
|-------|------------------------|
| ATP tour main draws | every year (about 95% of matches; a bit lower in 2025-26) |
| Tour qualifying | about 60-85% in 2015-18, nearly 100% from 2019 |
| Challenger | nearly 100%, every year |
| ITF M15/M25 | **none before 2025**, about 97% in 2025 and 2026 (to 1 June) |
| Results added by `update_results.py` (since June 2026) | used when TennisMyLife's file has them, otherwise games won |

Tested the usual way (picked on 2021-2023, scored on 2024+, against the same
model without it):

| Version | Test log loss change | Noise | Verdict |
|---------|--------------------:|------:|---------|
| **Points won, games where no point stats** | **-0.0034** (better every test year) | 0.0004 | **Kept** (now on) |
| Games won only | -0.0030 | 0.0003 | Slightly worse than using points |
| Half points won, half plain win/loss | -0.0026 | 0.0002 | Weaker than going all in |

With the age rule on top, the whole model went from 0.5953 to **0.5922**
test log loss. That's about twice what the age rule gained, and it helps at
every level: most at ITF M15 (-0.005) and Challenger (-0.004), least on the ATP
tour (-0.001), where the market and plain Elo are already sharpest. The
best K went up from 250 to 300: because each result is now a more reliable
signal, the model can afford to move ratings faster.

Not built: separate serve and return ratings. Points won already combines
both, and the earlier "big server v poor returner" test found that how a
player wins his points adds almost nothing once you know how many he wins.

**Is it closer to Betfair?** `betfair_check.py` now prices every Betfair
match with both the old and new model and prints a "NEW MODEL v OLD MODEL"
table. That's the real test: run it (see step 4b).

### Extra rules tested (December 2026)

Each rule was tuned on 2021-2023 and scored on the 2024+ test matches, on its
own, against plain Elo (test log loss 0.5970). These numbers are from
before points-won ratings; re-tested on top of them, the age rule still wins
(-0.0014) and every other rule is still out. `evaluate.py` prints this table
every time you run it.

| Rule | Test log loss change | Verdict |
|------|---------------------:|---------|
| **Age**: 4 rating points off per year older than the opponent | **-0.0017** (better every test year) | **Kept** (now on) |
| Form: last 10 matches vs what Elo expected | -0.0001 | Dropped: within noise |
| Head to head vs what Elo expected | 0 (tuning picked "off") | Dropped |
| Fatigue: 3h+ match the round before, same event | about 0 | Not on by default (see below) |
| Lefty v righty | 0 (tuning picked "off") | Dropped: lefties win exactly as often as Elo expects |
| Big server v poor returner | -0.0001 (better every test year) | Not on: promising but only just at the noise line |
| **Big server on grass**: 20 rating points per 3.3% of ace-rate edge, grass only | -0.0027 on grass matches (noise 0.0019, better every test year) | **On** (judged on grass matches only, see below) |

With the age rule the overall test log loss is **0.5953** (was 0.5970).

What this means in tennis terms:
- **Age is the real one.** Elo is slow to notice that young players are still
  improving and older ones are fading. Teenagers win about 3 points more often
  than plain Elo says, and over-35s about 5 points less. This shows up the same
  way in 2018-2023 and in 2024-2026.
- **Form and head to head add nothing on top of Elo.** Elo already *is* a
  form measure (recent results move the rating), and once ratings are taken
  into account, past meetings don't predict the next one any better.
- **Fatigue is real but rare.** Players coming off a 3h+ match the round
  before won 43% of the time when Elo expected 46%, in every period checked.
  But only about 1 match in 100 has this, so it can't move the overall score.
  `price_match.py --tired-a` / `--tired-b` applies it (20 points) when you know
  a player is tired. Caveats: the data has no match dates (only the tournament
  start date), so "the round before in the same best-of-3 event" stands in for
  "yesterday", and match length is only recorded at ATP tour and Challenger
  level.
- **Lefty v righty does nothing.** Across 25,000 lefty-v-righty matches the
  lefty won 50.0% when Elo expected 50.1%. Even on grass the gap is tiny. If
  being a lefty helps, it already shows up in that player's results and Elo.
- **Big servers do better on grass than Elo expects (on since December 2026).**
  On grass, when one player's ace rate (last 30 matches with stats) is
  clearly higher, about 3+ percentage points, he won about 59% of the time
  when the model expected 54%. That held in 2021-23 and again in 2024-26. On
  clay it reverses slightly. The rule only touches grass matches, so it's
  judged on grass matches only (1,493 in the test years): log loss -0.0027,
  noise 0.0019, better in 2024, 2025 and 2026. That's a looser bar than the
  usual "twice the noise", accepted because a grass-only rule can't hurt any
  other match and every check points the same way. `evaluate.py` re-checks it
  each run and switches it off if it stops holding. `price_match.py` prints
  both players' ace rates and how many points the rule moved on grass.
  Details: experiments/grass_serve.
- **Big server v poor returner is a maybe.** Uses each player's ace rate and
  return points won over their last 30 matches with stats (columns `w_ace`,
  `w_svpt`, `w_1stWon`, `w_2ndWon` and the `l_` versions). Those stats exist
  for ATP tour and Challenger matches, but only about 1 in 4 ITF matches. The
  player with the "big serve v poor return" edge won about 1 point more often
  than Elo expected, in both tuning and test years, but that's only just above
  luck. Worth re-testing as more data arrives.

### Court speed (December 2026)

`court_speed.py` rates every tournament's court from the aces hit there, allowing for who was playing
(100 = average; typical hard 114, clay 75, grass 125). Fast examples: Brisbane 140, Bogota for clay 105.
It uses only tournaments that started earlier. It picks up altitude and indoor conditions through the aces,
but the data doesn't say indoor or outdoor, so a city with both on one surface gets a single mixed number.

Two rules use it, and together they replace the big-server-on-grass rule:
- **Big server x court speed** (30): the player with the higher ace rate gains points on fast courts, loses on slow ones.
- **Speed preference** (2): players who have beaten expectations on faster (or slower) courts are expected to again.
  Most of this one's gain comes from surface (clay v hard) rather than the individual court.

Test log loss 0.5921 to **0.5914** (-0.0007, noise 0.0002): better in 2024 and 2025, very slightly worse in the
part-year 2026. Against Betfair's 2024 closing prices the gap shrank by about an eighth, but Betfair is still sharper.
`evaluate.py` re-tests it each run. Details: experiments/court_speed.

### Hard no-bet rules in price_match.py

`price_match.py` still shows the price, but suggests no stake when:
- **Either player is over 33** on the day you run it (age is worked out from
  the data and rolled forward to today). Over-33s are overrated by plain Elo,
  so this is a sensible filter. The age rule above also corrects their price.
- **Either player has fewer than 30 rated matches.** The data doesn't show a
  cliff: the model's prices for newer players score fine. But between 20 and
  50 matches it's slightly over-confident, and with few results the market
  usually knows more (junior record, injuries). 30 is a middle ground. Change
  `MIN_MATCHES_TO_BET` in `price_match.py` if you want it stricter.
- **Head-to-head alert:** the model wants to back a player who is 3 or more
  behind in the head to head with this opponent (0-3, 1-4, 2-5...). The data
  doesn't back this one up: favourites with a bad head to head won *more* than
  expected in 2021-2023 and *less* in 2024-2026, from only about 165 matches
  each time. It's a caution filter that costs you very few bets, not a proven edge.

"Beats rankings" is the minimum bar. "Beats the bookie" is the real one, and it
is still unmeasured for Challenger/ITF.

---

## Setup (once)

1. Install Python 3.10 or newer from python.org.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```

## How to use it, in order

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `python download_data.py` | Downloads results 2015 to June 2026 into `data/` (about 50 MB) |
| 1b | `python update_results.py` | Adds every ATP tour, qualifying and Challenger result since June 2026 and rebuilds the ratings. `price_match.py` also does this by itself when the last update is 12+ hours old |
| 2 | `python evaluate.py` | Tunes and tests the model (takes 5 to 10 minutes). Saves the best settings, and decides whether points-won ratings stay on |
| 3 | `python elo_model.py` | Saves current ratings to `outputs/ratings.csv` and prints the top players |
| 4 | `python market_check.py` | Compares the model with Pinnacle on ATP tour matches (needs odds files, see below) |
| 4b | `python betfair_check.py` | Compares the model with Betfair prices at every level, Challenger and ITF included, and old model v new (needs Betfair's historical data file, see below) |
| 5 | `python price_match.py "Name One" "Name Two" clay --odds 1.85 1.95 --log` | Prices a match, shows the edge, logs it. Add `--tournament "Canberra"` to price in court speed. Add `--tired-a` or `--tired-b` if a player played 3h+ yesterday |
| - | `python court_speed.py canberra` | Shows how fast a court is (leave the name off for the fastest and slowest) |
| 6 | `python tracker.py` | Paper-trading report: profit, closing line value, model vs market |
| - | `python betting_math.py` | Worked example of the betting maths |

**Player names in step 5.** Type the player's full name as it appears in the
data. Capitals, accents and hyphens don't matter ("alex de-minaur" works). If a
name isn't found, the script stops, logs nothing, and lists close spellings
(for example, typing just "Wawrinka" suggests "Stan Wawrinka"). Copy one and run
it again. If two players in the data share a name, it also stops rather than
guess, because a price for the wrong player looks just as confident as a right one.

---

## The concepts, in plain language

**Implied probability.** Decimal odds of 2.50 mean "a $1 bet returns $2.50".
The price implies the bookie thinks the chance is 1 / 2.50 = 40%.

**The bookie's margin.** Add up both players' implied probabilities and you get
more than 100%. For example, 1.80 and 2.00 give 55.6% + 50.0% = 105.6%. The
extra 5.6% is the bookie's built-in profit. **Removing the margin** means
scaling both back so they add to 100%. That gives the market's honest opinion:
52.6% and 47.4%. Lower-tier tennis margins are often 6-8%, versus 2-3% at
Pinnacle on big matches. That's a big hurdle to clear.

**Expected value (EV).** EV per $1 = your probability x odds - 1. If you think
a player wins 55% of the time and the price is 2.00, EV = +10 cents per dollar.
EV is only as good as your probability. If your model is worse than the market,
most "value" it finds is the model's error. That's why `price_match.py` refuses
to suggest bets when the model and market disagree by more than 10 points.

**Kelly staking.** Full Kelly says to stake edge / (odds - 1) of your bankroll.
It grows money fastest *if your probabilities are exactly right*. They never
are, and full Kelly swings wildly, so use **1/4 Kelly** (the default here) and
never more than 1/2.

**Closing line value (CLV).** The price just before the match starts is the
market's best estimate. If you regularly bet at better prices than the fair
closing price, you are probably beating the market, even before profits show.
Profit needs hundreds of bets to separate skill from luck. CLV shows up much
sooner.

**Log loss and Brier score.** These score probabilities, not just picks. They
punish confident wrong calls, which are exactly what cost money. See the top of
`evaluate.py`.

**Out-of-sample.** You only judge a model on matches it didn't learn from. Here
that's guaranteed: every prediction is made before that match's result is
used. Settings are chosen on 2021-2023 and only scored on 2024+.

---

## Measuring edge against real odds

1. **Main tour (free, historical): tennis-data.co.uk.** Go to
   http://www.tennis-data.co.uk/alldata.php, download the ATP results files
   for 2024, 2025 and 2026, put them in an `odds/` folder, and run
   `python market_check.py`. It reports the model's log loss against
   Pinnacle's margin-free probabilities, and a pretend flat-stake betting test.
   Expect Pinnacle to win. Use it as your scoreboard: each improvement should
   shrink the gap.

   It also runs a **blend test**: it mixes a little of the model (5% to 50%)
   into Pinnacle's probability and checks whether the mix has lower log loss
   than Pinnacle alone. The mixing weight is picked on one year and scored on
   the other, with a 95% range to show how much is luck. A mix that beats
   Pinnacle on a year it never saw ("HELPS") means the model knows something
   the market doesn't, even if the model loses to Pinnacle on its own.
2. **Every level, from Betfair's historical data.** Download Betfair's free
   BASIC tennis data (historicdata.betfair.com), put the `.tar` file in a
   `betfair/` folder next to the scripts (don't unpack it), run
   `python update_results.py` and then `python betfair_check.py`. It takes
   the last price traded before each match started, finds both players in the
   data by name (and tells you how many it couldn't find), prices each match
   with the model as it stood that day, and compares log loss by level
   (ATP tour, Challenger, ITF) with a 95% luck range. It runs the same blend
   test as market_check.py, picking the weight on one half of the period and
   scoring it on the other. ITF results stop in June 2026, so ITF ratings are
   stale and the ITF numbers will flatter Betfair until that's fixed.
3. **Challenger/ITF (the markets you care about): log them yourself.** For
   each match you price, record the odds at PointsBet, Sportsbet or PlayUp when
   you look, then again just before the match (closing odds), and the result.
   `price_match.py --log` writes the first part. You fill in closing odds and
   the winner in `tracking/paper_bets.csv` (Excel works fine). Log every match
   you price, not just the ones you'd bet. That's how you measure model vs
   market without picking favourites.
4. **The Odds API (the-odds-api.com).** Has a free tier with a monthly request
   limit and can automate collecting current prices. Check which tennis
   tournaments and which Australian bookmakers it covers before relying on it.
   Lower-tier events may be patchy.

Aim for **300+ logged matches** before drawing conclusions about profit, and
watch CLV well before then.

---

## Keeping data current

Jeff Sackmann's `tennis_atp` repository is gone (it returns "not found", and
other projects have reported the same). `download_data.py` uses an archive
copy that ends on **1 June 2026**. `update_results.py` fills the gap.

**Where new results come from.** TennisMyLife
(stats.tennismylife.org/tennis-match-database) keeps a free copy of every ATP
tour, tour qualifying and Challenger match in nearly the same layout as
Sackmann's files, updated daily (often during tournaments). `update_results.py`:

1. downloads this year's files and the "ongoing tournaments" files,
2. matches each player to the same player in Sackmann's data by name,
   checking country and birth year (TennisMyLife uses ATP ids, Sackmann his
   own numbers). Players it can't match get a new id and start at 1500,
3. skips matches Sackmann already has, and saves the rest as
   `data/atp_matches_tml_new.csv`, which every script reads automatically.

Tested by pretending Sackmann's data ended on 1 June 2025 and filling the rest
of 2025 from TennisMyLife's tour file: 99.3% of the real matches came back
with the right two players, and 325 of 328 players matched (the 3 misses were
Davis Cup players with no earlier matches). Check the "Treated as new" names it
prints: if you recognise an established player, his name is spelled
differently in the two sources. Fix it by putting his Sackmann id in the
`model_id` column of `data/tml_id_map.csv`.

**It runs by itself.** `price_match.py` runs the update before pricing if the
last one is more than 12 hours old (it carries on with the saved results if
the site can't be reached; `--no-update` skips it). Elo is recalculated from
all the results every time you price a match, so new matches count straight
away. You don't need to schedule anything. If you'd still like your Mac to
update every morning, run `crontab -e` in Terminal and add one line (change
the folder to yours):

```
0 7 * * * cd ~/Downloads/tennis-model && /usr/bin/env python3 update_results.py >> update.log 2>&1
```

**The gap that's left: ITF M15/M25.** No free source has ITF results after
June 2026. Options, from cheapest:

- Paid tennis APIs that list ITF coverage, such as api-tennis.com,
  Goalserve, and the Matchstat API. Prices and how complete their ITF data is
  vary a lot; most have a free trial worth checking against a week of ITF
  draws before you pay.
- Enter ITF results yourself for the events you bet on.
- Accept the gap: use ITF prices only for players who also play Challengers,
  and heed the "out of date" warning in `price_match.py`.

**Licence note.** Sackmann's data is licensed CC BY-NC-SA 4.0, which means
non-commercial use only. TennisMyLife's terms are similar: personal,
educational and non-commercial research use only, no redistributing their
files, and written permission needed for commercial use (for example selling
tips or publishing the model's prices on a site with ads). Using it to learn and research is clearly fine.
Whether personal betting for profit counts as "commercial" is a grey area.
Read the licence and decide for yourself, or use a paid source for anything you
bet real money on. Don't upload the data files anywhere public. They're
excluded from git in this repository.

---

## Where your tennis knowledge can beat a plain Elo model

Elo only knows who beat whom, and on what surface. You know far more. Good
features to test next, one at a time, measuring each with `evaluate.py` and
`market_check.py`:

- **Fatigue.** Matches played in the last 7-14 days, coming through
  qualifying. (A long match the round before is already tested: see above.) (`outputs/predictions.csv` already has
  "days since last event" for each player to get you started.)
- **Travel and scheduling.** Continent or time-zone changes, back-to-back weeks
  in different regions, the end of a long clay swing.
- **Conditions within a surface.** Altitude (Bogota, Quito), indoor or outdoor,
  ball type. Court speed is now measured from aces (see above), but not which of these caused it.
- **Motivation and the calendar.** Points to defend, a player chasing a
  Slam-qualifying ranking cut-off, home wildcards, the last events of the
  season.
- **New and returning players.** Juniors turning pro and players coming back
  from injury start badly rated. Your judgement may beat the model here.
- **Retirement and injury risk.** Recent retirements or medical timeouts.

The professional way to add these is a small logistic regression on top of the
Elo probability. That's a good second project once you're comfortable here.

---

## Risks specific to lower-tier tennis

- **Integrity.** ITF M15/M25 and some Challengers are the level of pro sport
  most often flagged for match-fixing by the International Tennis Integrity
  Agency. Wild price moves can mean the market knows something you can't
  model. Be wary of big model-vs-market gaps.
- **Retirements.** About 3.6% of matches in this data end in a retirement.
  Bookies settle these differently (some void the bet, others settle after a
  set is completed). Check each bookie's tennis rules.
- **Limits.** Australian bookies cap lower-tier tennis stakes low, and often
  restrict accounts that win consistently. A real edge may only be bettable
  in small amounts.
- **In-play.** Australian law doesn't allow online in-play betting with
  licensed bookies. This model is for pre-match prices.
- **Noise.** Lower-tier players play fewer tracked matches and change fast
  (young players improve within months). Ratings are noisier than for top-100
  players.

Bet only what you're comfortable losing, and paper-trade first. If gambling
stops being fun, Gambling Help Online (gamblinghelponline.org.au,
1800 858 858) is free and confidential.

---

## Files

| File | Purpose |
|------|---------|
| `download_data.py` | Downloads results (archive of Jeff Sackmann's data) |
| `update_results.py` | Adds ATP tour, qualifying and Challenger results since June 2026 (TennisMyLife) |
| `elo_model.py` | Surface-aware Elo ratings |
| `court_speed.py` | How fast each tournament's court is, from aces |
| `evaluate.py` | Honest out-of-sample test and tuning |
| `market_check.py` | Model vs Pinnacle on ATP tour matches |
| `betting_math.py` | Implied probability, margin removal, EV, Kelly |
| `price_match.py` | Price an upcoming match, log it |
| `tracker.py` | Paper-trading report: profit, CLV, model vs market |
| `tracking/paper_bets.csv` | Your odds and paper-bet log |

Data: Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0
(github.com/JeffSackmann/tennis_atp), via the archive at
github.com/Aneeshers/tennis-sackmann-archive. Results since June 2026:
TennisMyLife (stats.tennismylife.org), non-commercial use.
