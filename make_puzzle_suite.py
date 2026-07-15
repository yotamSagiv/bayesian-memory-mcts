# make_puzzle_suite.py
"""
Builds a stratified puzzle suite from the Lichess puzzle database.

Streams lichess_db_puzzle.csv.zst (via zstdcat), filters for quality,
and reservoir-samples puzzles per rating band. Output columns follow the
Lichess convention: `FEN` is the position *before* the opponent's setup
move; `Moves[0]` is that setup move and `Moves[1]` is the first solution
move. The experiment code applies Moves[0] to obtain the puzzle position.

Usage:
    python make_puzzle_suite.py [--per-band 25] [--seed 0]
"""
import argparse
import csv
import random
import subprocess
import sys

DB_PATH = "data/lichess_db_puzzle.csv.zst"
OUT_PATH = "data/puzzle_suite.csv"

RATING_BANDS = [(800, 1200), (1200, 1600), (1600, 2000), (2000, 2400)]

MIN_POPULARITY = 80
MIN_PLAYS = 500
MAX_SOLUTION_PLIES = 6  # Moves field includes the setup move: 1 + solution


def band_of(rating):
    for i, (lo, hi) in enumerate(RATING_BANDS):
        if lo <= rating < hi:
            return i
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-band", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # One reservoir per rating band
    reservoirs = [[] for _ in RATING_BANDS]
    seen = [0] * len(RATING_BANDS)

    proc = subprocess.Popen(["zstdcat", DB_PATH], stdout=subprocess.PIPE, text=True)
    reader = csv.DictReader(proc.stdout)

    n_rows = 0
    for row in reader:
        n_rows += 1
        try:
            rating = int(row["Rating"])
            popularity = int(row["Popularity"])
            plays = int(row["NbPlays"])
        except (ValueError, KeyError):
            continue

        if popularity < MIN_POPULARITY or plays < MIN_PLAYS:
            continue

        moves = row["Moves"].split()
        if len(moves) < 2 or len(moves) > 1 + MAX_SOLUTION_PLIES:
            continue

        b = band_of(rating)
        if b is None:
            continue

        # Reservoir sampling within band
        seen[b] += 1
        keep = {
            "PuzzleId": row["PuzzleId"],
            "FEN": row["FEN"],
            "Moves": row["Moves"],
            "Rating": rating,
            "Themes": row["Themes"],
        }
        if len(reservoirs[b]) < args.per_band:
            reservoirs[b].append(keep)
        else:
            j = rng.randrange(seen[b])
            if j < args.per_band:
                reservoirs[b][j] = keep

    proc.stdout.close()
    proc.wait()

    suite = [p for res in reservoirs for p in res]
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["PuzzleId", "FEN", "Moves", "Rating", "Themes"])
        writer.writeheader()
        writer.writerows(suite)

    print(f"Scanned {n_rows} rows; band counts (eligible): {seen}")
    print(f"Wrote {len(suite)} puzzles to {OUT_PATH}")


if __name__ == "__main__":
    main()
