"""Compare a completed benchmark with the frozen ENCODE and GTEx paper tables."""

import argparse
import csv
from functools import cache
import math
from pathlib import Path


PAPER = Path(__file__).resolve().parents[1] / "paper"
TABLES = {
    "performance.tsv": ("model",),
    "paired_jsd.tsv": ("model", "comparator"),
    "figure2_seed_jsd.tsv": ("model", "seed"),
}
DISCRETE = {"seeds", "tissues", "donors", "genes", "groups", "replicates", "bootstrap_seed"}


@cache
def read_table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path("results"),
                        help="Output directory of reproduce.sh (default: results)")
    args = parser.parse_args()
    errors = []
    checked = 0
    try:
        for reference, keys in TABLES.items():
            for expected in read_table(PAPER / reference):
                source = Path(expected["source"]).relative_to("results")
                query = {key: expected[key] for key in keys}
                matches = [row for row in read_table(args.results / source)
                           if all(row[key] == value for key, value in query.items())]
                label = f"{source} {query}"
                if len(matches) != 1:
                    errors.append(f"{label}: expected one row, found {len(matches)}")
                    continue
                for column, value in expected.items():
                    if column in keys or column in ("panel", "source"):
                        continue
                    observed = matches[0][column]
                    if column in DISCRETE:
                        equal = int(observed) == int(value)
                    else:
                        equal = math.isclose(float(observed), float(value), rel_tol=0, abs_tol=1e-6)
                    if not equal:
                        errors.append(f"{label} {column}: observed {observed}, expected {value}")
                checked += 1
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not compare benchmark tables: {exc}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"Matched {checked} paper rows across ENCODE test and GTEx lung "
          "(absolute tolerance 1e-6, exact support counts).")


if __name__ == "__main__":
    main()
