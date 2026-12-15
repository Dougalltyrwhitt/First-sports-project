"""
STEP 1b: Bring the results up to date (run this before pricing matches).

Why this exists
---------------
download_data.py gets Jeff Sackmann's results, but the only copy still online
stops on 1 June 2026. Without newer results the ratings miss everything since:
form, injuries, young players improving. This script fills the gap from a
second free source and keeps it filled.

Where the new results come from
-------------------------------
TennisMyLife (stats.tennismylife.org/tennis-match-database) keeps a free,
daily-updated copy of every ATP tour, tour qualifying and Challenger match, in
almost exactly Sackmann's CSV layout. This script downloads this year's (and,
if needed, last year's) files, plus the "ongoing tournaments" files so events
still in progress count too.

What it does NOT cover: ITF M15/M25. No free source has those. ITF-only
players keep their 1 June 2026 rating until you add a source for them (see
the README, "Keeping data current").

Licence: TennisMyLife allows personal, educational and non-commercial research
use only, and you may not redistribute the files. Commercial use (for example
selling tips or publishing the model's prices on a site with ads) needs their
written permission. Same spirit as Sackmann's licence. Keep data/ private.

How the two sources are joined
------------------------------
1. Player ids. Sackmann numbers players (104925); TennisMyLife uses ATP ids
   ("D643"). We match each TennisMyLife player to a Sackmann player by name,
   checking nationality and birth year where the name is shared. A player we
   can't match is new: he gets a new number (9,000,000 and up) and starts at
   1500 like any new player. Every match decision is saved in
   data/tml_id_map.csv so it stays the same on every run (and you can fix a
   wrong one by editing that file).
2. Overlap. Matches already in Sackmann's files (same two players, within 3
   weeks) are skipped, so nothing is counted twice.
3. The result is written to data/atp_matches_tml_new.csv. elo_model.py reads
   every data/atp_matches_*.csv, so price_match.py, evaluate.py and
   elo_model.py all use the new matches automatically from then on.

Usage (from the tennis-model folder):
    python update_results.py              # download, merge, then rebuild outputs/ratings.csv
    python update_results.py --no-ratings # skip the ratings rebuild (faster)

Run it as often as you like. Each run starts from fresh downloads, so it is
safe to run daily (see README for making your Mac do that by itself).
"""

import argparse
import datetime as dt
import glob
import os
import re
import subprocess
import sys
import time
import unicodedata

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RAW_DIR = os.path.join(DATA_DIR, "tml_raw")
OUT_FILE = os.path.join(DATA_DIR, "atp_matches_tml_new.csv")
ID_MAP_FILE = os.path.join(DATA_DIR, "tml_id_map.csv")

TML = "https://stats.tennismylife.org"
FIRST_NEW_ID = 9_000_000
OVERLAP_DAYS = 21   # the two sources can date the same tournament a few days apart
BIRTH_SLACK = 1.5   # years: same name but birth years further apart = different player

# TennisMyLife's tour level codes -> Sackmann's (elo_model.py's LEVEL_NAMES).
LEVEL_MAP = {"250": "A", "500": "A", "A": "A", "M": "M", "G": "G", "D": "D", "F": "F", "O": "O"}


def normalise(name):
    """Same as price_match.py: ignore capitals, accents, hyphens and extra spaces."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return " ".join(re.sub(r"[-.'’]", " ", name).lower().split())


# ---------------------------------------------------------------- downloading

def file_list():
    """Ask the site which CSV files it has. Returns a list of paths, or [] if that fails."""
    try:
        r = requests.get(f"{TML}/api/data-files", timeout=60)
        r.raise_for_status()
        found = []

        def walk(x):  # the answer is JSON; collect every string that looks like a CSV path
            if isinstance(x, str) and x.lower().endswith(".csv"):
                found.append(x.split("/data/", 1)[-1].lstrip("/"))
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(r.json())
        return found
    except (requests.RequestException, ValueError):
        return []


def files_to_get(years):
    """(path on the site, kind) for each file we want. kind is 'tour', 'quali' or 'chall'."""
    listed = file_list()
    wanted = []
    for year in years:
        y = str(year)
        if listed:
            for path in listed:
                name = os.path.basename(path).lower()
                if not name.startswith(y) or "wta" in name or "itf" in name:
                    continue
                if name == f"{y}.csv":
                    wanted.append((path, "tour"))
                elif "quali" in name:
                    wanted.append((path, "quali"))
                elif "chall" in name:
                    wanted.append((path, "chall"))
        else:  # listing unavailable: try the usual names
            wanted += [(f"{y}.csv", "tour"), (f"atp_quali/{y}_atp_quali.csv", "quali"),
                       (f"{y}_challenger.csv", "chall"), (f"challenger/{y}_challenger.csv", "chall")]
    # Tournaments still being played live in separate files.
    ongoing = [p for p in listed if "ongoing" in p.lower() and "wta" not in p.lower()] or \
              ["ongoing_tourneys.csv", "challenger_ongoing_tourneys.csv"]
    wanted += [(p, "chall" if "chall" in p.lower() else "tour") for p in ongoing]
    return list(dict.fromkeys(wanted))


def download(years):
    os.makedirs(RAW_DIR, exist_ok=True)
    tables = []
    for path, kind in files_to_get(years):
        url = f"{TML}/data/{path}"
        try:
            r = requests.get(url, timeout=120)
        except requests.RequestException as e:
            print(f"failed   {path} ({e.__class__.__name__})")
            continue
        if r.status_code == 404:
            continue  # a guessed name that doesn't exist: fine
        if not r.ok:
            print(f"failed   {path} (HTTP {r.status_code})")
            continue
        local = os.path.join(RAW_DIR, path.replace("/", "_"))
        with open(local, "wb") as f:
            f.write(r.content)
        t = pd.read_csv(local, low_memory=False)
        if "winner_name" not in t.columns or t.empty:
            continue
        t["kind"] = kind
        tables.append(t)
        print(f"got      {path}  ({len(t):,} matches, {kind})")
    if not tables:
        raise SystemExit("Couldn't download anything from stats.tennismylife.org. "
                         "Check your internet connection, or whether the site has moved.")
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- the existing data

def load_sackmann():
    """Sackmann's matches (not ours), one row per player appearance."""
    files = [f for f in sorted(glob.glob(os.path.join(DATA_DIR, "atp_matches_*.csv")))
             if os.path.abspath(f) != os.path.abspath(OUT_FILE)]
    if not files:
        raise SystemExit(f"No data in {DATA_DIR}. Run download_data.py first.")
    cols = ["tourney_date", "winner_id", "winner_name", "winner_ioc", "winner_age",
            "loser_id", "loser_name", "loser_ioc", "loser_age"]
    df = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in files], ignore_index=True)
    df = df.dropna(subset=["winner_id", "loser_id"])
    df["date"] = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    return df


def player_index(sack):
    """Normalised name -> list of known players with that name (id, nationality, birth year, last seen)."""
    rows = []
    for side in ("winner", "loser"):
        part = sack[[f"{side}_id", f"{side}_name", f"{side}_ioc", f"{side}_age", "date"]]
        part.columns = ["id", "name", "ioc", "age", "date"]
        rows.append(part)
    p = pd.concat(rows, ignore_index=True)
    p["birth"] = p["date"].dt.year + p["date"].dt.dayofyear / 365.25 - p["age"]
    g = p.groupby("id").agg(name=("name", "last"), ioc=("ioc", "last"),
                            birth=("birth", "median"), last=("date", "max")).reset_index()
    g["norm"] = g["name"].map(normalise)
    index = {}
    for r in g.itertuples(index=False):
        index.setdefault(r.norm, []).append(r)
        # Also file under "first initial + surname" for a second-chance lookup.
        parts = r.norm.split()
        if len(parts) >= 2:
            index.setdefault(("initial", parts[0][0], parts[-1]), []).append(r)
        # And by country, for names written differently ("Albert Ramos" v "Albert Ramos-Vinolas").
        index.setdefault(("country", r.ioc), []).append(r)
    return index


# ---------------------------------------------------------------- matching players

def choose(cands, ioc, birth):
    """Pick the one candidate that fits nationality and birth year, or None if unsure."""
    def fits(c):
        if birth == birth and c.birth == c.birth and abs(birth - c.birth) > BIRTH_SLACK:
            return False  # same name, born years apart: a different person
        if isinstance(ioc, str) and isinstance(c.ioc, str) and ioc != c.ioc and len(cands) > 1:
            return False  # only used to split shared names (players do switch countries)
        return True
    ok = [c for c in cands if fits(c)]
    return ok[0] if len(ok) == 1 else None


def map_players(tml, index):
    """TennisMyLife id -> model id (Sackmann's number, or a new one). Saved between runs."""
    old = pd.read_csv(ID_MAP_FILE, dtype={"tml_id": str}) if os.path.exists(ID_MAP_FILE) else \
        pd.DataFrame(columns=["tml_id", "model_id", "name", "how"])
    mapping = dict(zip(old["tml_id"], old["model_id"].astype(int)))
    rows = old.to_dict("records")
    next_id = max([FIRST_NEW_ID - 1] + [m for m in mapping.values() if m >= FIRST_NEW_ID]) + 1

    seen = []
    for side in ("winner", "loser"):
        part = tml[[f"{side}_id", f"{side}_name", f"{side}_ioc", f"{side}_age", "date"]].copy()
        part.columns = ["tid", "name", "ioc", "age", "date"]
        seen.append(part)
    seen = pd.concat(seen).dropna(subset=["tid"])
    seen["birth"] = seen["date"].dt.year + seen["date"].dt.dayofyear / 365.25 - seen["age"]
    players = seen.groupby("tid").agg(name=("name", "last"), ioc=("ioc", "last"), birth=("birth", "median"))

    for tid, r in players.iterrows():
        tid = str(tid)
        if tid in mapping:
            continue
        norm = normalise(r["name"])
        pick, how = choose(index.get(norm, []), r["ioc"], r["birth"]), "name"
        if pick is None and not index.get(norm):
            parts = norm.split()
            if len(parts) >= 2:  # "Alex de Minaur" vs "Alex De Minaur Jr": try initial + surname
                cands = [c for c in index.get(("initial", parts[0][0], parts[-1]), [])
                         if isinstance(c.ioc, str) and c.ioc == r["ioc"]]
                pick, how = choose(cands, r["ioc"], r["birth"]), "initial+surname+country"
            if pick is None and r["birth"] == r["birth"]:
                # Same country, born within ~6 months, and sharing a name ("Roberto Cid" v
                # "Roberto Cid Subervi", "Bu Yunchaokete" v "Yunchaokete Bu").
                words = {w for w in norm.split() if len(w) >= 3}
                cands = [c for c in index.get(("country", r["ioc"]), [])
                         if c.birth == c.birth and abs(c.birth - r["birth"]) < 0.5
                         and words & {w for w in c.norm.split() if len(w) >= 3}]
                if len(cands) == 1:
                    pick, how = cands[0], "country+birth+part of name"
        if pick is not None:
            mapping[tid] = int(pick.id)
            rows.append({"tml_id": tid, "model_id": int(pick.id), "name": r["name"], "how": how})
        else:
            mapping[tid] = next_id
            rows.append({"tml_id": tid, "model_id": next_id, "name": r["name"], "how": "new player"})
            next_id += 1
    pd.DataFrame(rows).to_csv(ID_MAP_FILE, index=False)
    return mapping, pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def update():
    """Download, merge and save. Returns nothing; prints a report."""
    sack = load_sackmann()
    cutoff = sack["date"].max()
    print(f"Sackmann data ends {cutoff:%Y-%m-%d}. Fetching newer results from TennisMyLife...\n")

    years = range(cutoff.year, dt.date.today().year + 1)
    tml = download(years)
    tml = tml.dropna(subset=["winner_id", "loser_id", "tourney_date", "surface"])
    tml["date"] = pd.to_datetime(tml["tourney_date"].astype(float).astype(int).astype(str), format="%Y%m%d")
    tml = tml[tml["date"] >= cutoff - pd.Timedelta(days=OVERLAP_DAYS)].copy()
    for side in ("winner", "loser"):
        tml[f"{side}_id"] = tml[f"{side}_id"].astype(str)

    mapping, id_map = map_players(tml, player_index(sack))
    tml["winner_id"] = tml["winner_id"].map(mapping)
    tml["loser_id"] = tml["loser_id"].map(mapping)

    # Levels in Sackmann's codes. Challenger files are all "C"; tour/qualifying keep the event's level.
    tml["tourney_level"] = tml["tourney_level"].astype(str).map(LEVEL_MAP).fillna("A")
    tml.loc[tml["kind"] == "chall", "tourney_level"] = "C"

    # The same match can sit in a yearly file and an "ongoing" file: keep one.
    tml["pair"] = [frozenset(x) for x in zip(tml["winner_id"], tml["loser_id"])]
    tml = tml.drop_duplicates(subset=["tourney_id", "round", "pair"], keep="first")

    # Skip anything Sackmann already has (same two players, within OVERLAP_DAYS).
    recent = sack[sack["date"] >= cutoff - pd.Timedelta(days=2 * OVERLAP_DAYS)]
    known = {}
    for w, l, d in zip(recent["winner_id"].astype(int), recent["loser_id"].astype(int), recent["date"]):
        known.setdefault(frozenset((w, l)), []).append(d)
    dup = [any(abs((d - k).days) <= OVERLAP_DAYS for k in known.get(p, [])) for p, d in zip(tml["pair"], tml["date"])]
    new = tml[~pd.Series(dup, index=tml.index)].drop(columns=["pair", "kind", "date"])
    new = new.sort_values(["tourney_date", "tourney_id"])
    new.to_csv(OUT_FILE, index=False)

    # ------------------------------------------------ report
    level_names = {"G": "Grand Slam", "M": "Masters", "A": "ATP tour / qualifying", "F": "Tour finals",
                   "D": "Davis Cup", "C": "Challenger"}
    print(f"\nAdded {len(new):,} matches played after Sackmann's data ends "
          f"({sum(dup):,} overlapping ones skipped).")
    print(new["tourney_level"].map(level_names).fillna("Other").value_counts().to_string())
    print(f"Newest tournament in the data now starts {pd.to_datetime(str(int(new['tourney_date'].max())), format='%Y%m%d'):%Y-%m-%d}."
          if len(new) else "No new matches found.")
    used = set(new["winner_id"]) | set(new["loser_id"])
    in_new = id_map[id_map["model_id"].isin(used)]
    fresh = in_new[in_new["how"] == "new player"]
    print(f"\nPlayers in the new matches: {len(in_new):,}. Matched to existing players: {len(in_new) - len(fresh):,}. "
          f"Treated as new: {len(fresh):,} (they start at 1500).")
    if len(fresh):
        print("A few of the new ones (if you recognise an established player here, his name is spelled "
              "differently in the two sources: put his Sackmann id in data/tml_id_map.csv):")
        print("  " + ", ".join(fresh["name"].head(15)))
    print("\nNOT covered: ITF M15/M25 results after "
          f"{cutoff:%d %B %Y}. ITF-only players' ratings are frozen at that date.")
    print(f"Saved {os.path.relpath(OUT_FILE, HERE)}. price_match.py, evaluate.py and elo_model.py use it automatically.")


def update_if_old(max_age_hours=12):
    """Used by price_match.py: update first if the last update is older than max_age_hours.
    Never stops pricing: if the update fails (no internet, site down), it says so and carries on."""
    if os.path.exists(OUT_FILE) and time.time() - os.path.getmtime(OUT_FILE) < max_age_hours * 3600:
        return
    print("Results are more than 12 hours old: updating first (skip with --no-update)...\n")
    try:
        update()
    except (SystemExit, Exception) as e:  # a failed update must not stop you pricing
        print(f"\nUpdate failed ({e}). Carrying on with the results already saved.")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ratings", action="store_true", help="don't rebuild outputs/ratings.csv afterwards")
    args = ap.parse_args()
    update()
    if not args.no_ratings:
        print("\nRebuilding ratings (elo_model.py)...\n")
        subprocess.run([sys.executable, os.path.join(HERE, "elo_model.py")], check=False)


if __name__ == "__main__":
    main()
