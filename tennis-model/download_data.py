"""
STEP 1: Download men's pro tennis results (Challenger, ITF and ATP tour).

Where the data comes from
-------------------------
Jeff Sackmann (Tennis Abstract) built the best free tennis results dataset:
every ATP tour match, every Challenger and tour qualifying match, and every
ITF "Futures" (M15/M25) match, going back decades.

His original GitHub repository (github.com/JeffSackmann/tennis_atp) appeared
to be offline when this project was built (December 2026), so this script
downloads from an archive copy of it:
    https://github.com/Aneeshers/tennis-sackmann-archive
That archive is a snapshot taken in June 2026, so THE DATA STOPS AT THE
START OF JUNE 2026. See the README for why that matters and what to do.

Licence: the data is CC BY-NC-SA 4.0 (non-commercial). Read the README
section on this before you rely on it for betting.

Usage (from the tennis-model folder):
    python download_data.py              # 2015 to 2026 (about 50 MB)
    python download_data.py 2019 2026    # choose a first and last year
"""

import os
import sys

import requests

BASE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/HEAD/atp/"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# Three files per year:
#   atp_matches_YYYY.csv             -> ATP tour main draws
#   atp_matches_qual_chall_YYYY.csv  -> Challengers + tour qualifying
#   atp_matches_futures_YYYY.csv     -> ITF M15 / M25 ("Futures")
# We download all three: players move up and down between levels all the
# time, and matches across levels are how the model compares them.
KINDS = ["atp_matches_{}.csv", "atp_matches_qual_chall_{}.csv", "atp_matches_futures_{}.csv"]


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 2015
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    os.makedirs(DATA_DIR, exist_ok=True)

    for year in range(first, last + 1):
        for kind in KINDS:
            name = kind.format(year)
            out = os.path.join(DATA_DIR, name)
            if os.path.exists(out):
                print(f"have     {name}")
                continue
            r = requests.get(BASE + name, timeout=60)
            if r.status_code == 404:
                print(f"missing  {name} (not in the archive)")
                continue
            r.raise_for_status()
            with open(out, "wb") as f:
                f.write(r.content)
            print(f"saved    {name}  ({len(r.content) / 1e6:.1f} MB)")

    print(f"\nDone. Files are in {DATA_DIR}")


if __name__ == "__main__":
    main()
