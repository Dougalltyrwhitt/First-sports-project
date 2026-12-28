"""
How fast is each tournament's court? Worked out from aces.

There is no free list of court speeds going back years, but every ATP tour and
Challenger match (and ITF since 2025) records aces, and faster courts give more
aces. So a court's speed here is:

    aces actually hit there / aces those same players would hit on an average court

100 = an average court. 130 = 30% more aces than those players normally hit
(fast). 60 = 40% fewer (slow). The players matter: ten big servers at one event
would make any court look fast if you just counted aces, so each player's own
ace rate, and how many aces he normally lets opponents hit, are allowed for.

Because it's measured from aces, it picks up anything that makes a serve harder
to return: the surface, altitude (Bogota and Quito are the fastest clay),
indoor conditions and the balls. It can't tell you which of those it was. The
data doesn't say indoor or outdoor, so a city with both kinds of event on the
same surface gets one mixed number.

Honesty rule: a match only ever uses the speed worked out from tournaments that
STARTED EARLIER. Results from the same event, or from later years, never count.
A tournament with little history is pulled toward the average for its surface.

Run it to see the list:
    python court_speed.py            # saves outputs/court_speeds.csv, prints fastest and slowest
    python court_speed.py canberra   # just the courts whose name contains "canberra"
"""

import difflib
import os
import re
import sys
import unicodedata
from collections import defaultdict, deque

import numpy as np
import pandas as pd

AVG_ACE = 0.065          # aces per serve point on an "average" court (sets what 100 means)
SURFACE_START = {"Hard": 0.075, "Clay": 0.045, "Grass": 0.095}  # rough start values, soon replaced by data
SURFACE_PRIOR = 4000.0   # how much data those start values count for (in expected aces)
COURT_PRIOR = 100.0      # a court needs about this many expected aces (one event) before its own
                         # numbers count for more than the average for its surface
PLAYER_WINDOW = 30       # a player's last 30 matches with stats
PLAYER_PRIOR = 150.0     # serve points of "average player" mixed into every player's ace rate


def court_name(name):
    """'M25 Canberra', 'Canberra CH' and 'Canberra 2 CH' -> 'canberra' (same place, same key)."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    name = re.sub(r"\bch\b|\bchallenger\b|\bitf\b|\bm\d+\b|\+h\b|\bf\d+\b|\b\d+\b", " ", name)
    return " ".join(re.sub(r"[^a-z ]", " ", name).split())


def _rate(matches):
    """Aces compared with what an average player would have hit in the same matches (1 = average)."""
    aces = sum(m[0] for m in matches)
    expected = sum(m[1] for m in matches)
    prior = PLAYER_PRIOR * AVG_ACE
    return (aces + prior) / (expected + prior)


def court_speeds(df):
    """
    Go through every match in date order. Returns
      speeds: one number per row of df, log(speed), known BEFORE that tournament started
      courts: {(court name, surface): (log speed today, expected aces it rests on, matches)}
      surfaces: {surface: log speed of an average court on it today}
    (Logs, so that "twice as fast" and "half as fast" are the same distance from average, 0.)
    """
    court = defaultdict(lambda: [0.0, 0.0, 0])   # (name, surface) -> aces, expected aces, matches
    surf = {s: [r * SURFACE_PRIOR / AVG_ACE, SURFACE_PRIOR] for s, r in SURFACE_START.items()}
    serve = defaultdict(lambda: deque(maxlen=PLAYER_WINDOW))   # aces hit
    allow = defaultdict(lambda: deque(maxlen=PLAYER_WINDOW))   # aces let through as returner

    def speed_of(key):
        s = surf.setdefault(key[1], [SURFACE_PRIOR, SURFACE_PRIOR])
        average = s[0] / s[1]
        aces, expected, _ = court[key] if key in court else (0.0, 0.0, 0)
        return (aces + COURT_PRIOR * average) / (expected + COURT_PRIOR)

    names = {n: court_name(n) for n in df["tourney_name"].unique()}
    stats = ((df["w_svpt"] > 20) & (df["l_svpt"] > 20) & df["w_ace"].notna() & df["l_ace"].notna()).to_numpy()
    cols = ["date", "tourney_name", "surface", "winner_id", "loser_id", "w_ace", "w_svpt", "l_ace", "l_svpt"]
    speeds = np.empty(len(df))
    waiting, today = [], None

    def add_waiting():
        for key, aces, expected in waiting:
            c, s = court[key], surf[key[1]]
            c[0] += aces
            c[1] += expected
            c[2] += 1
            s[0] += aces
            s[1] += expected
        waiting.clear()

    order = np.argsort(df["date"].to_numpy(), kind="stable")   # court speed must run in date order
    rows = df[cols].iloc[order]
    for i, m in zip(order, rows.itertuples(index=False)):
        if m.date != today:   # a new start date: events that started before it now count
            add_waiting()
            today = m.date
        key = (names[m.tourney_name], m.surface)
        speed = speed_of(key)
        speeds[i] = np.log(speed)
        if not stats[i]:
            continue
        w, l = m.winner_id, m.loser_id
        w_serve, l_serve, w_allow, l_allow = _rate(serve[w]), _rate(serve[l]), _rate(allow[w]), _rate(allow[l])
        base_w, base_l = AVG_ACE * m.w_svpt, AVG_ACE * m.l_svpt
        waiting.append((key, m.w_ace + m.l_ace, base_w * w_serve * l_allow + base_l * l_serve * w_allow))
        serve[w].append((m.w_ace, base_w * speed * l_allow))
        serve[l].append((m.l_ace, base_l * speed * w_allow))
        allow[l].append((m.w_ace, base_w * speed * w_serve))
        allow[w].append((m.l_ace, base_l * speed * l_serve))
    add_waiting()
    courts = {k: (float(np.log(speed_of(k))), c[1], c[2]) for k, c in list(court.items())}
    surfaces = {s: float(np.log(a / e)) for s, (a, e) in surf.items()}
    return speeds, courts, surfaces


def index(log_speed):
    """log speed -> the friendly number, 100 = average court."""
    return 100 * float(np.exp(log_speed))


def find_court(courts, name, surface):
    """(key, None) if this tournament is in the data on this surface, else (None, list of close names)."""
    target = court_name(name)
    here = [k for k in courts if k[1] == surface]
    if (target, surface) in courts:
        return (target, surface), None
    words = set(target.split())
    close = [k[0] for k in here if words and words <= set(k[0].split())]
    close += difflib.get_close_matches(target, [k[0] for k in here], n=5, cutoff=0.75)
    return None, list(dict.fromkeys(close))[:6]


def main():
    from elo_model import OUTPUT_DIR, load_matches
    df = load_matches()
    _, courts, surfaces = court_speeds(df)
    t = pd.DataFrame([{"court": k[0], "surface": k[1], "speed": round(index(v[0])), "matches_with_stats": v[2]}
                      for k, v in courts.items() if v[2] > 0]).sort_values("speed", ascending=False)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t.to_csv(os.path.join(OUTPUT_DIR, "court_speeds.csv"), index=False)
    print("\n100 = average court. Average by surface: " +
          ", ".join(f"{s} {index(v):.0f}" for s, v in surfaces.items()))
    if len(sys.argv) > 1:
        want = court_name(" ".join(sys.argv[1:]))
        print(t[t["court"].str.contains(want, regex=False)].to_string(index=False))
    else:
        known = t[t["matches_with_stats"] >= 60]
        for s in ("Hard", "Clay", "Grass"):
            g = known[known["surface"] == s]
            print(f"\n{s}: fastest\n{g.head(8).to_string(index=False)}\n{s}: slowest\n{g.tail(8).to_string(index=False)}")
    print("\nSaved outputs/court_speeds.csv (every court).")


if __name__ == "__main__":
    main()
