"""
What else is in the Betfair file, and is there enough TOTAL GAMES to test on?

betfair_check.py only reads match winner markets and skips the rest. This script
counts the ones it skipped, then looks closely at total games (over/under).

Run (from the tennis-model folder, with the venv on):
    python count_markets.py
or with the file somewhere else:
    python count_markets.py ~/Downloads/data.tar

It changes nothing in the models or the logger. It writes two files in outputs/:
    market_counts.txt        everything it prints
    total_games_prices.gz    the prices before the start for total games, games
                             handicap and match winner, men's ATP and Challenger
                             singles only, so the big file needn't be read again

How "usable" is decided
-----------------------
The question is whether a bet about 24 hours out can be compared with the price
at the start (CLV). So for one line, such as over/under 22.5, there must be:
    24h     a trade 18 to 30 hours before the start
    close   a trade in the last 12 hours before the start
LOOSE  = over or under traded at both times (the other side is worked out from it).
STRICT = over AND under traded at both times, and the two prices add up to 95-105%.
This free data shows last traded prices only. It has no amounts, so it can't say how
much money you could have got on.
"""

import bz2
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

import betfair_check as bc

HOUR = 3600_000
EARLY = (18, 30)       # hours before the start that count as "about 24h"
CLOSE_HOURS = 12       # same as betfair_check.py's MAX_STALE_HOURS
BOOK_RANGE = (0.95, 1.05)
ENOUGH = 500           # matches; below this a CLV average is mostly luck
TYPE = re.compile(rb'"marketType"\s*:\s*"([^"]+)"')
MEN_LEVELS = ["ATP tour", "Challenger"]
OUT_LINES = []


def say(text=""):
    print(text, flush=True)
    OUT_LINES.append(text)


def milliseconds(text):
    t = pd.Timestamp(text)
    return (t.tz_convert(None) if t.tzinfo else t).value // 10**6


def read_market(raw):
    """Any market -> type, names, result and every price before it went in-play."""
    md, off, hist = None, None, defaultdict(list)
    lines = raw.splitlines()
    for line in lines:
        if not line.strip():
            continue
        msg = json.loads(line)
        for mc in msg.get("mc", []):
            md = mc.get("marketDefinition") or md
            if md and md.get("inPlay"):
                off = msg["pt"]
                break
            for rc in mc.get("rc", []):
                if rc.get("ltp"):
                    hist[(rc["id"], float(rc.get("hc") or 0))].append((msg["pt"], rc["ltp"]))
        if off:
            break
    if md is None:
        return None
    for line in reversed(lines):          # the result is in the last market definition
        if b"marketDefinition" in line:
            md = [mc["marketDefinition"] for mc in json.loads(line)["mc"] if "marketDefinition" in mc][-1]
            break
    runners = [{"id": r["id"], "hc": float(r.get("hc") or 0), "name": str(r.get("name", "")),
                "status": r.get("status", "")} for r in md.get("runners", [])]
    return {"type": md.get("marketType", "?"), "name": md.get("name", ""), "event_id": str(md.get("eventId", "")),
            "event": md.get("eventName", ""), "betting": md.get("bettingType", ""),
            "start": milliseconds(md["marketTime"]) if md.get("marketTime") else None, "off": off,
            "commission": md.get("marketBaseRate"), "runners": runners,
            "prices": [[i, hc, h] for (i, hc), h in hist.items()]}


def is_total_games(m):
    """Games in the whole match (not one set, not one player)."""
    name = m["name"].lower()
    if re.search(r"\bset\b|\bsets\b|player", name):
        return False
    return m["type"] == "COMBINED_TOTAL" or bool(re.match(r"(total|match) games|over/?under .*games", name))


def is_handicap(m):
    return "HANDICAP" in m["type"] and "set" not in m["name"].lower()


def total_lines(m):
    """line -> {"over": prices, "under": prices}. The line is the handicap, or the number in the name."""
    names = {(r["id"], r["hc"]): r["name"] for r in m["runners"]}
    by_id = {r["id"]: r["name"] for r in m["runners"]}
    out = defaultdict(dict)
    for i, hc, hist in m["prices"]:
        name = names.get((i, hc), by_id.get(i, "")).lower()
        side = "over" if "over" in name or "more" in name else "under" if "under" in name or "less" in name else None
        number = re.search(r"\d+(\.\d+)?", name)
        line = abs(hc) or (float(number.group()) if number else None)
        if side and line:
            out[line][side] = hist
    return out


def last_between(hist, off, far, near):
    """Last price traded between `far` and `near` hours before the start."""
    got = [p for t, p in hist if off - far * HOUR <= t <= off - near * HOUR]
    return got[-1] if got else None


def check_total(m, off):
    """The things we need to know about one total games market."""
    res = {"traded": False, "early": False, "close": False, "loose": False, "strict": False, "lines": 0}
    for sides in total_lines(m).values():
        seen = {}
        for side, hist in sides.items():
            hist = [x for x in hist if x[0] < off]
            if hist:
                seen[side] = (last_between(hist, off, EARLY[1], EARLY[0]), last_between(hist, off, CLOSE_HOURS, 0))
        if not seen:
            continue
        res["traded"] = True
        res["lines"] += 1
        res["early"] |= any(e for e, _ in seen.values())
        res["close"] |= any(c for _, c in seen.values())
        res["loose"] |= any(e and c for e, c in seen.values())
        if len(seen) == 2 and all(e and c for e, c in seen.values()):
            books = [sum(1 / v[k] for v in seen.values()) for k in (0, 1)]
            res["strict"] |= all(BOOK_RANGE[0] <= b <= BOOK_RANGE[1] for b in books)
    return res


def read_all(paths):
    files = bc.betfair_files(paths)
    if not files:
        raise SystemExit(f"No Betfair files found in {', '.join(paths)}.")
    types, traded, examples = Counter(), Counter(), {}
    keep, winners, seen, bad, n = [], {}, set(), 0, 0
    for path in files:
        print(f"Reading {path} (this can take several minutes) ...", flush=True)
        for fname, raw in bc.stream_texts(path):
            base = os.path.basename(fname)
            if not re.match(r"\d+\.\d+", base) or base in seen:   # not a market, or in two files
                continue
            seen.add(base)
            n += 1
            if n % 20000 == 0:
                print(f"  {n:,} markets read", flush=True)
            try:
                if raw[:3] == b"BZh":
                    raw = bz2.decompress(raw)
                m = read_market(raw)
            except (OSError, ValueError, KeyError, TypeError, EOFError):
                m = None
            if m is None:
                bad += 1
                continue
            types[m["type"]] += 1
            traded[m["type"]] += bool(m["prices"])
            examples.setdefault(m["type"], f"{m['name']}: " + ", ".join(
                dict.fromkeys(r["name"] for r in m["runners"][:3])))
            m["id"] = base.replace(".bz2", "")
            if m["type"] == "MATCH_ODDS":
                if len(m["runners"]) == 2:
                    winners[m["event_id"]] = m
            elif is_total_games(m) or is_handicap(m):
                keep.append(m)
    return types, traded, examples, keep, winners, bad


def find_levels(winners, events):
    """event id -> level for singles where both men are in the results data. Women drop out here."""
    rows = []
    for e in events:
        m = winners.get(e)
        if not m or any("/" in r["name"] for r in m["runners"]):
            continue
        off = pd.Timestamp(m["off"] or m["start"], unit="ms")
        rows.append({"event_id": e, "off": off, "day": off.normalize(),
                     "name_a": m["runners"][0]["name"], "name_b": m["runners"][1]["name"]})
    if not rows:
        return {}
    df = bc.load_matches()
    df["est_date"] = bc.estimated_day(df)
    bf, _ = bc.match_names(pd.DataFrame(rows), df)
    bf = bc.label_levels(bf, df)
    bf = bf[bf["id_a"].notna() & bf["id_b"].notna()]
    return dict(zip(bf["event_id"], bf["level"]))


def main():
    types, traded, examples, keep, winners, bad = read_all(sys.argv[1:] or [bc.BETFAIR_DIR])
    say(f"\n1. EVERY MARKET TYPE IN THE FILE ({sum(types.values()):,} markets, {bad:,} unreadable)")
    say(f"{'type':28s}{'markets':>9s}{'traded before start':>21s}   example")
    for t, c in types.most_common(40):
        say(f"{t:28s}{c:9,}{traded[t]:21,}   {examples[t][:80]}")
    if len(types) > 40:
        say(f"...and {len(types) - 40} rarer types")

    totals = [m for m in keep if is_total_games(m)]
    print("\nWorking out which matches are men's ATP and Challenger singles ...", flush=True)
    try:
        levels = find_levels(winners, sorted({m["event_id"] for m in keep}))
    except Exception as e:   # still worth showing the counts if the results data is missing
        say(f"\nCouldn't match players to the results data ({e.__class__.__name__}: {e}).")
        levels = {}

    def start_of(m):
        w = winners.get(m["event_id"], {})
        times = [t for t in (m["off"], w.get("off")) if t]
        return min(times) if times else m["start"]

    say("\n2. TOTAL GAMES MARKETS, before the start")
    say(f"{'':26s}{'matches':>9s}{'traded':>8s}{'~24h':>7s}{'close':>7s}{'LOOSE':>7s}{'STRICT':>8s}")
    groups = defaultdict(dict)
    for m in totals:
        off = start_of(m)
        if off is None:
            continue
        r, e = check_total(m, off), m["event_id"]
        for g in ("Everything (incl. women)", levels.get(e, "Not matched / women")):
            old = groups[g].get(e)
            groups[g][e] = r if old is None else {k: max(old[k], r[k]) for k in r}
    for g in ["Everything (incl. women)"] + MEN_LEVELS + sorted(
            set(groups) - {"Everything (incl. women)", *MEN_LEVELS}):
        v = list(groups[g].values())
        say(f"{g:26s}{len(v):9,}" + "".join(f"{sum(x[k] for x in v):{w},}" for k, w in (
            ("traded", 8), ("early", 7), ("close", 7), ("loose", 7), ("strict", 8))))
    say("LOOSE = over or under traded at ~24h and again near the start, on the same line.")
    say("STRICT = both sides did, and their prices add up properly.")

    men = [r for g in MEN_LEVELS for r in groups[g].values()]
    loose, strict = sum(r["loose"] for r in men), sum(r["strict"] for r in men)
    say("\n3. ANSWER")
    if not totals:
        say("No total games markets in this file, so it can't be tested on old Betfair prices.")
    elif not levels:
        say("Total games is in the file, but the men's matches couldn't be picked out. Send me this output.")
    else:
        word = ("ENOUGH for a CLV test" if strict >= ENOUGH else
                "MAYBE enough, but only with rougher prices" if loose >= ENOUGH else "NOT ENOUGH for a CLV test")
        say(f"Men's ATP and Challenger singles: {loose:,} matches usable loosely, {strict:,} strictly. {word}.")

    os.makedirs(bc.OUTPUT_DIR, exist_ok=True)
    prices = os.path.join(bc.OUTPUT_DIR, "total_games_prices.gz")
    wanted = {e for e, lv in levels.items() if lv in MEN_LEVELS}
    saved = [m for m in keep if m["event_id"] in wanted] + [winners[e] for e in sorted(wanted)]
    with gzip.open(prices, "wt", encoding="utf-8") as f:
        for m in saved:
            off = start_of(m)
            m = {**m, "level": levels[m["event_id"]], "used_start": off,
                 "prices": [[i, hc, [x for x in h if off is None or x[0] < off]] for i, hc, h in m["prices"]]}
            f.write(json.dumps(m, separators=(",", ":")) + "\n")
    text = os.path.join(bc.OUTPUT_DIR, "market_counts.txt")
    with open(text, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT_LINES) + "\n")
    print(f"\nSaved {text}\nSaved {prices} ({len(saved):,} markets, {os.path.getsize(prices) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
