"""
Would betting 2 to 4 DAYS before a match beat betting about 24 hours before?

Same Betfair file and same idea as early_price_check.py, but further out. Most
markets only open a day or so before, so this mainly covers big tournaments,
and there are far fewer matches: read the 95% ranges, not just the averages.

Run (from the tennis-model folder, after update_results.py and evaluate.py):
    python days_out_check.py
or with the file somewhere else:
    python days_out_check.py ~/Downloads/data.tar

How it works
------------
* For each match it takes the FIRST trustworthy price in each window:
      3+ days    72 hours or more before the start
      2-3 days   48 to 72 hours before
      2+ days    the two above together (first price 48 hours or more before)
      24h        18 to 30 hours before
  Trustworthy = both players traded within the last hour, the two prices add up
  to 95%-105%, and the market has settled: each player's price has been set at
  least 3 times already and the last change was no bigger than 5 points of win
  chance. Without the settled rule the test is junk: the very first trades are
  often freak prices nobody could rely on (55.0 on a player who was 4.1 half a
  day later) and a few of those make the average CLV look like +20%.
  The close is the last trade before the start.
* The model is re-priced for each window using only results from before the day
  of THAT price, so a bet 3 days out knows nothing from the last 3 days.
* Main rule: EV over 10% after 5% commission, both players 33 or under and
  with 30+ rated matches. EV over 3% is shown too, because it has more bets.
* CLV = what $1 at your price is worth if the fair closing price is right,
  after commission. "Fake" models are the real model's numbers shuffled between
  matches: early prices settling down gives even them some CLV.
* The fairest test is the last one: only matches with a price at BOTH times.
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

HOUR = 3600_000
WINDOWS = {"3+ days": (72, 1000), "2-3 days": (48, 72), "2+ days": (48, 1000), "24h": (18, 30)}
FRESH_MINUTES = 60
BOOK_RANGE = (0.95, 1.05)
SETTLED_TRADES = 3        # prices each player must already have traded at
MAX_JUMP = 0.05           # biggest allowed last move, in win chance (1 / price)
COMMISSION = 0.05
EDGES = [0.10, 0.03]
MAX_AGE = 33
MIN_MATCHES_TO_BET = 30
MIN_BETS = 20
N_FAKE = 500
BIG = {"Grand Slam", "Masters"}


# ============================================================ prices

def settled(h, i):
    """Has this player's price changed a few times, without a big last jump? (Uses only the past.)"""
    return i + 1 >= SETTLED_TRADES and (i == 0 or abs(1 / h[i][1] - 1 / h[i - 1][1]) <= MAX_JUMP)


def first_price(ha, hb, lo_ms, hi_ms):
    """First moment in (lo_ms, hi_ms] when both prices were fresh and added up: (time, odds a, odds b)."""
    i = j = -1
    for t in sorted({x[0] for x in ha + hb if x[0] <= hi_ms}):
        while i + 1 < len(ha) and ha[i + 1][0] <= t:
            i += 1
        while j + 1 < len(hb) and hb[j + 1][0] <= t:
            j += 1
        if t <= lo_ms or i < 0 or j < 0 or t - min(ha[i][0], hb[j][0]) > FRESH_MINUTES * 60_000:
            continue
        if not (settled(ha, i) and settled(hb, j)):
            continue
        oa, ob = ha[i][1], hb[j][1]
        if oa > 1 and ob > 1 and BOOK_RANGE[0] <= 1 / oa + 1 / ob <= BOOK_RANGE[1]:
            return t, oa, ob
    return None


def read_market(raw):
    """One singles match odds market that went in-play -> its prices in every window, or None."""
    if raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    if b'"MATCH_ODDS"' not in raw[:20000]:
        return None
    md, off, hist = None, None, {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        for mc in msg.get("mc", []):
            md = mc.get("marketDefinition") or md
            if md and md.get("inPlay"):
                off = msg["pt"]
                break
            for rc in mc.get("rc", []):
                if "ltp" in rc:
                    hist.setdefault(rc["id"], []).append((msg["pt"], rc["ltp"]))
        if off:
            break
    if off is None:
        return None
    # The result is in the last market definition.
    for line in reversed(raw.splitlines()):
        if b"marketDefinition" in line:
            md = [mc["marketDefinition"] for mc in json.loads(line)["mc"] if "marketDefinition" in mc][-1]
            break
    runners = md.get("runners", [])
    if len(runners) != 2 or any("/" in str(r.get("name", "")) for r in runners):
        return None
    if sorted(r.get("status") for r in runners) != ["LOSER", "WINNER"]:
        return None
    ha, hb = (hist.get(r["id"], []) for r in runners)
    if not ha or not hb or off - min(ha[-1][0], hb[-1][0]) > bc.MAX_STALE_HOURS * HOUR:
        return None
    ca, cb = ha[-1][1], hb[-1][1]
    if ca <= 1 or cb <= 1 or not BOOK_RANGE[0] <= 1 / ca + 1 / cb <= BOOK_RANGE[1]:
        return None
    row = {"off": pd.Timestamp(off, unit="ms"), "name_a": runners[0]["name"], "name_b": runners[1]["name"],
           "a_won": runners[0]["status"] == "WINNER", "close_a": (1 / ca) / (1 / ca + 1 / cb), "prices": {}}
    for label, (lo, hi) in WINDOWS.items():
        got = first_price(ha, hb, off - hi * HOUR, off - lo * HOUR)
        if got:
            row["prices"][label] = got
    return row


def load(paths):
    rows = []
    for path in bc.betfair_files(paths):
        print(f"Reading {path} ...")
        for name, raw in bc.stream_texts(path):
            try:
                row = read_market(raw)
            except (OSError, ValueError, KeyError, TypeError):
                row = None
            if row:
                row["market_id"] = os.path.basename(name)
                rows.append(row)
    if not rows:
        raise SystemExit(f"No usable Betfair markets found in {', '.join(paths)}.")
    m = pd.DataFrame(rows).drop_duplicates("market_id").sort_values("off").reset_index(drop=True)
    m["day"] = m["off"].dt.normalize()
    return m


def event_levels(m, df):
    """Level with Grand Slams and Masters kept apart (label_levels lumps them into 'ATP tour')."""
    games = bc.results_by_player(df)
    out = []
    for r in m.itertuples():
        found = [g[4] for g in games.get(int(r.id_a), []) if g[1] == int(r.id_b)
                 and bc.SAME_MATCH_DAYS[0] <= (r.day - g[0]).days <= bc.SAME_MATCH_DAYS[1]]
        out.append(found[0] if found else r.level)
    return out


def ages(t, df):
    parts = []
    for s in ("winner", "loser"):
        x = df[[f"{s}_id", f"{s}_age", "date"]].dropna()
        parts.append(pd.DataFrame({"id": x[f"{s}_id"].astype(int),
                                   "born": x["date"] - pd.to_timedelta(x[f"{s}_age"] * 365.25, unit="D")}))
    born = pd.concat(parts).groupby("id")["born"].median()
    return pd.concat([(t["day"] - t[f"id_{s}"].astype(int).map(born)).dt.days / 365.25 for s in "ab"],
                     axis=1).max(axis=1, skipna=False)


# ============================================================ tests

def bets(t, p, edge):
    """Every bet as a table: match, profit, CLV after commission (both sides are checked)."""
    parts = []
    for s in "ab":
        ps, close = (p, t["close_a"]) if s == "a" else (1 - p, 1 - t["close_a"])
        won = t["a_won"].to_numpy(bool) == (s == "a")
        net = 1 + (t[f"odds_{s}"].to_numpy() - 1) * (1 - COMMISSION)
        on = ps * net - 1 > edge
        parts.append(pd.DataFrame({"match": t["match"].to_numpy()[on],
                                   "profit": np.where(won, net - 1, -1.0)[on],
                                   "clv": (net * close.to_numpy() - 1)[on]}))
    return pd.concat(parts, ignore_index=True)


def fakes(t, edge, rng):
    p = t["p_model_a"].to_numpy()
    return np.array([bets(t, rng.permutation(p), edge)["clv"].mean() for _ in range(N_FAKE)])


def show(name, t, edge, rng):
    b = bets(t, t["p_model_a"].to_numpy(), edge)
    head = f"  {name:34s}{len(t):7,} matches {len(b):5,} bets"
    if len(b) < MIN_BETS:
        print(head + "   too few bets to say anything")
        return b
    lo, hi = bootstrap_interval(b["clv"].to_numpy())
    r_lo, r_hi = bootstrap_interval(b["profit"].to_numpy())
    f = fakes(t, edge, rng)
    print(f"{head}   CLV {b['clv'].mean():+.1%} ({lo:+.1%} to {hi:+.1%}), median {b['clv'].median():+.1%}   fake {np.nanmean(f):+.1%}, "
          f"top {np.nanpercentile(f, 97.5):+.1%}   ROI {b['profit'].mean():+.0%} ({r_lo:+.0%} to {r_hi:+.0%})")
    return b


def boot_diff(x, y, matches, rng, runs=4000):
    """95% range of (average CLV of bets x) - (average CLV of bets y), resampling whole matches."""
    def sums(b):
        g = b.groupby("match")["clv"].agg(["sum", "size"]).reindex(matches, fill_value=0)
        return g["sum"].to_numpy(), g["size"].to_numpy()
    (sx, nx), (sy, ny) = sums(x), sums(y)
    i = rng.integers(0, len(matches), (runs, len(matches)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sx[i].sum(1) / nx[i].sum(1) - sy[i].sum(1) / ny[i].sum(1)
    return np.nanpercentile(d, [2.5, 97.5])


def main():
    m = load(sys.argv[1:] or [bc.BETFAIR_DIR])
    params = {**DEFAULT_PARAMS, **(load_params() or {})}
    df = load_matches()
    df["est_date"] = bc.estimated_day(df)
    m, _ = bc.match_names(m, df)
    m = m[m["id_a"].notna() & m["id_b"].notna()].reset_index(drop=True)
    m = bc.label_levels(m, df)
    m["event_level"] = event_levels(m, df)
    m["match"] = m.index

    # One row per match per window, with the model priced on the day of that price.
    rows = []
    for r in m.to_dict("records"):
        for label, (t, oa, ob) in r.pop("prices").items():
            when = pd.Timestamp(t, unit="ms")
            rows.append({**r, "window": label, "day": when.normalize(), "odds_a": oa, "odds_b": ob,
                         "p_early": (1 / oa) / (1 / oa + 1 / ob),
                         "hours": (r["off"] - when).total_seconds() / 3600})
    t = bc.price_with_model(pd.DataFrame(rows), df, params)
    t["oldest"] = ages(t, df)
    ok = (t["matches_a"] >= MIN_MATCHES_TO_BET) & (t["matches_b"] >= MIN_MATCHES_TO_BET) & (t["oldest"] <= MAX_AGE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t.assign(allowed=ok).drop(columns=["id_a", "id_b"]).to_csv(
        os.path.join(OUTPUT_DIR, "days_out_check.csv"), index=False)

    print(f"\n{len(m):,} men's matches with a good closing price, {m['off'].min():%b %Y} to {m['off'].max():%b %Y}")
    print("\n1. HOW MANY HAD A TRUSTWORTHY PRICE THAT EARLY?")
    print(f"  {'window':10s}{'matches':>9s}{'typical hours':>15s}{'your rules allow':>18s}   by level (all matches)")
    for w in WINDOWS:
        g = t[t["window"] == w]
        lv = ", ".join(f"{k} {v}" for k, v in g["event_level"].value_counts().items())
        print(f"  {w:10s}{len(g):9,}{g['hours'].median():15.0f}{ok[g.index].sum():18,}   {lv}")

    a = t[ok]
    print("\n2. HOW GOOD IS THE PRICE? (log loss, lower is better; diff in thousandths, minus = model better)")
    for w in WINDOWS:
        g = a[a["window"] == w]
        if len(g) < MIN_BETS:
            print(f"  {w:10s} only {len(g)} matches")
            continue
        won = g["a_won"].to_numpy(bool)
        loss = {k: per_match_loss(clip(np.where(won, g[k], 1 - g[k]))) for k in ("p_early", "close_a", "p_model_a")}
        d = loss["p_model_a"] - loss["p_early"]
        lo, hi = bootstrap_interval(d)
        print(f"  {w:10s}{len(g):6,} matches   early price {loss['p_early'].mean():.4f}   close {loss['close_a'].mean():.4f}"
              f"   model {loss['p_model_a'].mean():.4f}   model v early {1000 * d.mean():+.0f} ({1000 * lo:+.0f} to {1000 * hi:+.0f})")

    rng = np.random.default_rng(3)
    print("\n3. PRETEND BETS (CLV and ROI after commission, 95% ranges)")
    for edge in EDGES:
        print(f"\n  EV over {edge:.0%}")
        for w in WINDOWS:
            g = a[a["window"] == w]
            show(w, g, edge, rng)
            show(f"{w}, Slams + Masters only", g[g["event_level"].isin(BIG)], edge, rng)

    print("\n4. THE FAIR TEST: the same matches, 2+ days out v 24h out")
    early, late = (a[a["window"] == w].set_index("match", drop=False).rename_axis(None) for w in ("2+ days", "24h"))
    both = early.index.intersection(late.index)
    early, late = early.loc[both], late.loc[both]
    print(f"  {len(both):,} matches had a trustworthy price at both times.")
    for edge in EDGES:
        print(f"\n  EV over {edge:.0%}")
        x, y = show("bet 2+ days out", early, edge, rng), show("bet 24h out", late, edge, rng)
        if min(len(x), len(y)) >= MIN_BETS:
            lo, hi = boot_diff(x, y, both, rng)
            print(f"  Early minus 24h: {x['clv'].mean() - y['clv'].mean():+.1%} (95% range {lo:+.1%} to {hi:+.1%})")
    print("\nSaved outputs/days_out_check.csv. Last traded prices aren't always prices you could get in size,")
    print("so treat these numbers as the best case.")


if __name__ == "__main__":
    main()
