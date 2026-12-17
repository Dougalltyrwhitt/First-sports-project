"""
Could you beat Betfair by betting EARLY, before the price settles?

betfair_check.py compares the model with Betfair's CLOSING price (the last
trade before the start): the sharpest price there is. Prices a day or a few
hours before are softer, and getting on before the market moves is how many
modellers make money. This script tests that, using the same Betfair file.

Run (from the tennis-model folder, after update_results.py):
    python early_price_check.py
or with the file somewhere else:
    python early_price_check.py ~/Downloads/data.tar

What it measures, for each level (ATP tour, Challenger, ITF):
1. Log loss of the model v Betfair's price 24 hours, 6 hours and 2 hours
   before the start, and at the close. Is the early market beatable?
2. Does the price MOVE TOWARD THE MODEL? "Share of the gap closed": if the
   model said 60% and Betfair said 50% six hours out, and the price then
   moved to 52% at the close, the market closed 20% of the gap. Above 0%
   (with a 95% range that excludes 0) means the market tends to drift your
   way after you'd have bet. (It allows for early prices simply settling
   down, which would otherwise make ANY opinion look good.) That's closing line value, the best sign of a
   real edge, and it needs far fewer matches to show than profit does.
3. Pretend $1 back bets at the early price when model EV > 3% and > 10%
   (after 5% commission): profit, ROI, and closing line value (CLV): how
   much better your price was than the fair closing price. Positive average
   CLV is what professional bettors aim for. It's shown next to a "fake
   model" (the model's numbers shuffled between matches) so you can see how
   much CLV comes from the real model rather than from early prices settling.

Honesty rules
-------------
* The model only uses results from before the day you'd have bet (the day
  24 hours before the start), never the match itself.
* "Real money": Betfair's free BASIC data has last traded prices but not how
  much money traded. So an early price only counts if BOTH players traded in
  the hour before that moment, and the two prices roughly add up to 100%
  (between 95% and 105%). On quiet ITF markets that rules out a lot of
  early prices: the script tells you how many it had at each time.
* A last traded price is not always a price you could have got in size.
  Treat profits here as the best case.
"""

import bz2
import json
import os
import sys

import numpy as np
import pandas as pd

import betfair_check as bc
from elo_model import DEFAULT_PARAMS, OUTPUT_DIR, load_matches, load_params
from market_check import bootstrap_interval, clip, per_match_loss

HORIZONS = [("24h", 24), ("6h", 6), ("2h", 2), ("close", 0)]
FRESH_MINUTES = 60        # both players must have traded within this long before the moment
BOOK_RANGE = (0.95, 1.05)  # 1/price A + 1/price B must be in this range for the price to count
EDGES = [0.03, 0.10]
COMMISSION = 0.05


# ============================================================ reading prices at several moments

def read_market_history(raw):
    """Like betfair_check.read_market, but keeps each player's prices before the off."""
    if raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    if b'"MATCH_ODDS"' not in raw[:20000]:
        return None, "other market type"
    md_last, off_ms, market_time, hist = None, None, None, {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        pt = msg.get("pt", 0)
        for mc in msg.get("mc", []):
            md = mc.get("marketDefinition")
            if md:
                if md.get("marketType") != "MATCH_ODDS":
                    return None, "other market type"
                md_last = md
                market_time = md.get("marketTime", market_time)
                if md.get("inPlay") and off_ms is None:
                    off_ms = pt
            if off_ms is None:
                for rc in mc.get("rc", []):
                    if "ltp" in rc:
                        hist.setdefault(rc["id"], []).append((pt, rc["ltp"]))
    if md_last is None:
        return None, "no market details"
    runners = md_last.get("runners", [])
    if len(runners) != 2:
        return None, "not two runners"
    if any("/" in str(r.get("name", "")) for r in runners):
        return None, "doubles"
    status = [r.get("status") for r in runners]
    if sorted(status) != ["LOSER", "WINNER"]:
        return None, "no winner (void or unsettled)"
    if off_ms is None:
        if not market_time:
            return None, "no start time"
        start = pd.Timestamp(market_time)
        if start.tzinfo is not None:
            start = start.tz_convert(None)
        off_ms = start.value // 10**6
    off = pd.Timestamp(off_ms, unit="ms")
    row = {"market_id": md_last.get("id") or "", "off": off,
           "name_a": runners[0]["name"], "name_b": runners[1]["name"], "a_won": status[0] == "WINNER"}
    any_price = False
    for label, hours in HORIZONS:
        t = off_ms - hours * 3600_000
        got = []
        for r in runners:
            before = [x for x in hist.get(r["id"], []) if x[0] <= t]
            # Early prices must be fresh. The close is the last trade before the start, as in
            # betfair_check.py (ignored only if older than MAX_STALE_HOURS).
            limit = FRESH_MINUTES * 60_000 if hours else bc.MAX_STALE_HOURS * 3600_000
            got.append(before[-1] if before and t - before[-1][0] <= limit else None)
        oa = ob = np.nan
        if all(got) and got[0][1] > 1 and got[1][1] > 1:
            book = 1 / got[0][1] + 1 / got[1][1]
            if BOOK_RANGE[0] <= book <= BOOK_RANGE[1]:
                oa, ob = got[0][1], got[1][1]
                any_price = True
        row[f"odds_a_{label}"], row[f"odds_b_{label}"] = oa, ob
        row[f"p_a_{label}"] = (1 / oa) / (1 / oa + 1 / ob) if oa == oa else np.nan
    if not any_price:
        return None, "no price with recent trading at any time"
    return row, None


def load_history(paths):
    files = bc.betfair_files(paths)
    if not files:
        raise SystemExit(f"No Betfair files found. Put the .tar in {bc.BETFAIR_DIR}.")
    rows, skipped, n = [], {}, 0
    for path in files:
        print(f"Reading {path} ...")
        for name, raw in bc.stream_texts(path):
            n += 1
            try:
                row, why = read_market_history(raw)
            except (OSError, ValueError, KeyError, TypeError) as e:
                row, why = None, f"unreadable ({e.__class__.__name__})"
            if row is None:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            row["market_id"] = row["market_id"] or os.path.basename(name)
            rows.append(row)
            if n % 5000 == 0:
                print(f"  {n:,} files read")
    bf = pd.DataFrame(rows).drop_duplicates("market_id")
    print(f"Usable singles match odds markets: {len(bf):,}")
    for why, c in sorted(skipped.items(), key=lambda x: -x[1]):
        print(f"  skipped {c:6,}  {why}")
    if bf.empty:
        raise SystemExit("No usable markets.")
    # The model may only know results from before the day you'd have placed the bet (24h out).
    bf["day"] = (bf["off"] - pd.Timedelta(hours=24)).dt.normalize()
    return bf.sort_values("off").reset_index(drop=True)


# ============================================================ the tests

def winner_p(t, col_a):
    return clip(np.where(t["a_won"], t[col_a], 1 - t[col_a]))


def by_level(t):
    groups = [("All levels", t)]
    groups += [(lv, t[t["level"] == lv]) for lv in t["level"].value_counts().index
               if (t["level"] == lv).sum() >= bc.MIN_LEVEL_FOR_TABLE]
    return groups


def log_loss_by_time(t):
    print("\n" + "=" * 78)
    print("1. MODEL v BETFAIR AT EACH TIME (log loss, lower is better)")
    print("=" * 78)
    print("diff = model minus Betfair, in thousandths. Negative = model beat that price.")
    print("Each row uses only matches with a real price at that time, so the counts differ.\n")
    print(f"{'level':28s}{'time':>6}{'matches':>9}{'Betfair':>9}{'model':>9}{'diff':>8}   95% range")
    out = {}
    for name, g in by_level(t):
        for label, _ in HORIZONS:
            h = g[g[f"p_a_{label}"].notna()]
            if len(h) < 20:
                continue
            d = per_match_loss(winner_p(h, "p_model_a")) - per_match_loss(winner_p(h, f"p_a_{label}"))
            lo, hi = bootstrap_interval(d)
            out[(name, label)] = (len(h), d.mean(), lo, hi)
            print(f"{name:28s}{label:>6}{len(h):>9,}{per_match_loss(winner_p(h, f'p_a_{label}')).mean():>9.4f}"
                  f"{per_match_loss(winner_p(h, 'p_model_a')).mean():>9.4f}{1000 * d.mean():>+8.1f}"
                  f"   {1000 * lo:+.1f} to {1000 * hi:+.1f}")
        print()
    return out


def gap_closed(t):
    """
    How much of the gap between the model and the early price closes by the start,
    AFTER allowing for early prices simply settling down.

    Why the allowance: an early price is noisier than the close, so it drifts back
    toward the "true" price whatever happens. Any opinion at all, even a random one,
    will look like the market moved toward it some of the time. So we fit
    close move = a x (model - early price) + b x (early price - 50%) and report a:
    the part of the move that only the model explains.
    """
    print("=" * 78)
    print("2. DOES THE PRICE MOVE TOWARD THE MODEL? (share of the gap closed by the start)")
    print("=" * 78)
    print("0% = the market ignores the model's view. 100% = it ends up exactly at the model's price.")
    print("Negative = it moves AWAY from the model. Allows for early prices just settling down,")
    print("so a model that knows nothing scores about 0%. Only matches with an early AND closing price.\n")
    out = {}
    rng = np.random.default_rng(1)
    for name, g in by_level(t):
        for label, _ in HORIZONS[:-1]:
            h = g[g[f"p_a_{label}"].notna() & g["p_a_close"].notna()]
            if len(h) < 20:
                continue
            e = h[f"p_a_{label}"].to_numpy()
            x = np.column_stack([h["p_model_a"].to_numpy() - e, e - 0.5, np.ones(len(h))])
            y = h["p_a_close"].to_numpy() - e
            share = np.linalg.lstsq(x, y, rcond=None)[0][0]
            boots = []
            for _ in range(1000):
                i = rng.integers(0, len(h), len(h))
                boots.append(np.linalg.lstsq(x[i], y[i], rcond=None)[0][0])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out[(name, label)] = (len(h), share, lo, hi)
            print(f"  {name:28s} from {label:>4}: {len(h):6,} matches   share closed {share:+6.1%}"
                  f"   (95% range {lo:+.1%} to {hi:+.1%})")
    return out


N_FAKE = 200   # how many times the fake model is reshuffled


def collect_bets(t, p_model, edge, label):
    """
    Every bet the rule makes at this time, using model probabilities p_model (one per row of t).
    Returns a table: level, year, profit per $1 (after commission), and CLV before and after
    commission. CLV = what $1 at your price is worth if the fair closing price is the truth:
        before commission: price x p_close - 1
        after commission:  (1 + (price - 1) x 0.95) x p_close - 1   <- the one that pays
    """
    have = t[f"p_a_{label}"].notna().to_numpy()
    parts = []
    for side in ("a", "b"):
        p = p_model if side == "a" else 1 - p_model
        price = t[f"odds_{side}_{label}"].to_numpy()
        net = 1 + (price - 1) * (1 - COMMISSION)
        won = t["a_won"].to_numpy().astype(bool)
        won = won if side == "a" else ~won
        p_close = t["p_a_close"].to_numpy() if side == "a" else 1 - t["p_a_close"].to_numpy()
        bet = have & (p * net - 1 > edge)
        parts.append(pd.DataFrame({
            "level": t["level"].to_numpy()[bet], "year": t["off"].dt.year.to_numpy()[bet],
            "profit": np.where(won, net - 1, -1.0)[bet],
            "clv_gross": (price * p_close - 1)[bet], "clv": (net * p_close - 1)[bet]}))
    return pd.concat(parts, ignore_index=True)


def fake_clv(t, edge, label, rng):
    """
    CLV (after commission) of N_FAKE fake models: the model's probabilities shuffled between
    matches OF THE SAME LEVEL, so each fake has the same spread of opinions but knows nothing.
    Returns {level: array of N_FAKE average CLVs}. Its top 2.5% is what pure luck plus early
    prices settling down can produce: the real model has to beat that.
    """
    levels = t["level"].to_numpy()
    groups = {lv: np.where(levels == lv)[0] for lv in np.unique(levels)}
    base = t["p_model_a"].to_numpy()
    out = {}
    for _ in range(N_FAKE):
        fake = base.copy()
        for idx in groups.values():
            fake[idx] = base[rng.permutation(idx)]
        b = collect_bets(t, fake, edge, label)
        out.setdefault("All levels", []).append(b["clv"].mean())
        for lv, g in b.groupby("level"):
            out.setdefault(lv, []).append(g["clv"].mean())
    return {k: np.array(v) for k, v in out.items()}


def pretend_bets(t):
    print("\n" + "=" * 78)
    print("3. PRETEND $1 BACK BETS AT THE EARLY PRICE (after 5% commission)")
    print("=" * 78)
    print("CLV = what each $1 at your price is worth if the fair closing price is the truth,")
    print("AFTER Betfair's 5% commission (the number that pays). 'gross' = before commission.")
    print(f"'Fake' = the same bets picked by {N_FAKE} fake models (the model's numbers shuffled between")
    print("matches of the same level, so they know nothing). 'fake top' is the best 2.5% of them:")
    print("the real model's CLV range has to sit ABOVE that, not just above zero.\n")
    out = {}
    rng = np.random.default_rng(7)
    for edge in EDGES:
        print(f"  Bet when model EV > {edge:.0%}:")
        for label, _ in HORIZONS[:-1]:
            b = collect_bets(t, t["p_model_a"].to_numpy(), edge, label)
            fakes = fake_clv(t, edge, label, rng)
            for name in ["All levels"] + list(b["level"].value_counts().index):
                g = b if name == "All levels" else b[b["level"] == name]
                if len(g) < 20:
                    continue
                p = g["profit"].to_numpy()
                lo, hi = bootstrap_interval(p)
                clv = g["clv"].dropna().to_numpy()
                c_lo, c_hi = bootstrap_interval(clv) if len(clv) >= 20 else (np.nan, np.nan)
                f = fakes.get(name, np.array([np.nan]))
                f_mid, f_top = np.nanmean(f), np.nanpercentile(f, 97.5)
                by_year = {y: gy["clv"].mean() for y, gy in g.groupby("year") if len(gy) >= 20}
                out[(edge, label, name)] = dict(n=len(g), roi=p.mean(), clv=clv.mean(), c_lo=c_lo, c_hi=c_hi,
                                                gross=g["clv_gross"].mean(), f_mid=f_mid, f_top=f_top,
                                                by_year=by_year)
                print(f"    {label:>4} {name:26s}{len(g):6,} bets  ROI {p.mean():+6.1%} ({lo:+.0%} to {hi:+.0%})"
                      f"  CLV {clv.mean():+5.1%} ({c_lo:+.1%} to {c_hi:+.1%})  gross {g['clv_gross'].mean():+.1%}"
                      f"  fake {f_mid:+.1%}, fake top {f_top:+.1%}")
        print()
    return out


def verdict(losses, gaps, bets):
    print("=" * 78)
    print("WHAT IT MEANS")
    print("=" * 78)
    for (name, label), (n, mean, lo, hi) in losses.items():
        if label == "close" or name != "All levels" and n < 100:
            continue
        tag = "model BEAT the price" if hi < 0 else "Betfair sharper" if lo > 0 else "can't separate them"
        print(f"  {name}, {label} before: {tag} ({1000 * mean:+.1f})")
    print()
    for (name, label), (n, share, lo, hi) in gaps.items():
        if lo > 0:
            msg = "the price does move toward the model (the model knows something the early price doesn't)."
        elif hi < 0:
            msg = "the price moves AWAY from the model: the market knows something the model doesn't."
        else:
            msg = "no clear move either way."
        print(f"  {name}, from {label}: {msg}")
    print()
    good = {k: v for k, v in bets.items() if v["c_lo"] == v["c_lo"] and v["c_lo"] > max(0, v["f_top"])}
    print(f"  {len(bets)} bet groups were tested. Even with no edge at all, about 1 in 40 would pass by luck,")
    print("  so one or two passes on their own prove little. Groups that pass AND are positive in every year")
    print("  are the ones worth taking seriously.")
    if good:
        print("\n  CLV after commission above zero AND above the best fake models for:")
        for (edge, label, name), v in good.items():
            years = ", ".join(f"{y} {c:+.1%}" for y, c in sorted(v["by_year"].items()))
            steady = v["by_year"] and all(c > 0 for c in v["by_year"].values())
            print(f"    EV > {edge:.0%}, {label} out, {name}: CLV {v['clv']:+.1%} over {v['n']:,} bets"
                  f"   by year: {years or 'too few'}{'   <- positive every year' if steady else ''}")
        print("  If that's real, long-run ROI should be roughly the CLV. Test it going forward with")
        print("  tracker.py, at prices you can actually get, before real money.")
    else:
        print("\n  No bet group's CLV after commission beat both zero and the best fake models.")
    print("\n  Last traded prices aren't always prices you could get: early markets are thin, so the price")
    print("  you could actually back at was often a tick or two worse. Real CLV will be lower than shown.")


def main():
    paths = sys.argv[1:] or [bc.BETFAIR_DIR]
    bf = load_history(paths)
    params = {**DEFAULT_PARAMS, **(load_params() or {})}
    df = load_matches()
    df["est_date"] = bc.estimated_day(df)
    bf, finder = bc.match_names(bf, df)
    both = bf["id_a"].notna() & bf["id_b"].notna()
    men = both | bf["id_a"].notna() | bf["id_b"].notna()
    print(f"\nBoth players found in {both.sum():,} of {men.sum():,} men's matches ({both.sum() / max(men.sum(), 1):.0%}).")
    bf = bc.label_levels(bf, df)
    print("Pricing every match with the model as it stood the day before (a minute or two)...")
    bf = bc.price_with_model(bf, df, params)
    t = bf[bf["p_model_a"].notna() & (bf["matches_a"] >= bc.MIN_MATCHES) & (bf["matches_b"] >= bc.MIN_MATCHES)].copy()
    print(f"{len(t):,} matches where both players have {bc.MIN_MATCHES}+ rated matches.")
    print("Matches with a real price at each time: " +
          ", ".join(f"{label} {t[f'p_a_{label}'].notna().sum():,}" for label, _ in HORIZONS))
    if len(t) < 50:
        raise SystemExit("Too few matches to say anything.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t.drop(columns=["id_a", "id_b"]).to_csv(os.path.join(OUTPUT_DIR, "early_price_check.csv"), index=False)

    losses = log_loss_by_time(t)
    gaps = gap_closed(t)
    bets = pretend_bets(t)
    verdict(losses, gaps, bets)
    print("\nSaved outputs/early_price_check.csv (every match, prices at each time).")


if __name__ == "__main__":
    main()
