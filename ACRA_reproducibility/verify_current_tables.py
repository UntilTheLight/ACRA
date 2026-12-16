"""Reaggregate the saved participant/session records and verify Tables II, III and VI."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path
import re
from statistics import mean, stdev

COMMON_NAMES = {"EEGNet, full FT": ("EEGNet (full FT)", "EEGNet_fullFT"),
                "c-VEP EEGNet": ("CVEP_EEGNet_LNSE", "CVEP_EEGNet_LNSE"),
                "Public TransferLCMV": ("Public third-party TransferLCMV", "Public_TransferLCMV"),
                "Miao TTCA (adapted)": ("Miao TTCA (SOS numeric wrapper)", "Miao_TTCA"),
                "ACRA": ("Our (retained temporal-weighted N3)", "ACRA"),
                "ACRA-CF": ("Ordinary weighted-fit prior ridge (control)", "Weighted_prior_ridge")}
CELLS = re.compile(r"(\d+\.\d{2})\\pm(\d+\.\d{2})")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def group(rows, key):
    index = defaultdict(dict)
    for row in rows:
        group_key = row["model"], row["alignment"], int(row["k"])
        item = row[key]
        assert item not in index[group_key], (group_key, item)
        index[group_key][item] = row
    return index


def check(root, table, rows, summaries, size, local):
    groups = group(rows, "session" if local else "subject")
    stored = {(row["model"], row["alignment"], int(row["k"])): row for row in summaries}
    expected_ids = {f"s{i}" if local else str(i) for i in range(1, size + 1)}
    seen = set()
    model_count = 0
    for line in (root / "tables" / f"{table}.tex").read_text(encoding="utf-8").splitlines():
        if not CELLS.search(line):
            continue
        names, *fields = line.split(" & ")
        display = names.strip().removeprefix(r"\quad ")
        model = COMMON_NAMES.get(display, (display, display))[int(local)]
        assert len(fields) == 8, (table, display)
        model_count += 1
        for index, field in enumerate(fields):
            alignment = "none" if index < 4 else "EA"
            k = index % 4
            key = model, alignment, k
            assert key not in seen, key
            seen.add(key)
            records = groups[key]
            assert set(records) == expected_ids, (table, key)
            if local:
                for row in records.values():
                    assert (int(row["query_trials"]), int(row["blocks"]),
                            int(row["support_trials_per_query_block"])) == (60, 15, 4 * k)
                    assert int(row["checkpoints_complete"]) == int(row["checkpoints_expected"])
            values = [float(row["accuracy"]) for row in records.values()]
            summary = stored[key]
            reported_mean, reported_sd = (
                (float(summary["accuracy"]), float(summary["session_sd"])) if local else
                (float(summary["accuracy_mean"]), float(summary["accuracy_sd"])))
            assert isclose(reported_mean, mean(values), rel_tol=0, abs_tol=1e-10), key
            assert isclose(reported_sd, stdev(values), rel_tol=0, abs_tol=1e-10), key
            # Format the stored aggregation so one-ULP differences at .005 boundaries
            # do not change the same recorded number's two-decimal display.
            expected = f"{reported_mean:.2f}", f"{reported_sd:.2f}"
            matches = CELLS.findall(field)
            assert matches == [expected], (table, key, matches, expected)
    assert model_count == 14 and len(seen) == 112
    return len(seen)


def main(root):
    participants = read(root / "data/participants.csv")
    local = read(root / "data/external_sessions_individual.csv")
    checked = {}
    public_summaries = read(root / "data/summary.csv")
    for table, dataset, size in (("table1", "thielen", 30), ("table2", "cv100", 12)):
        group_rows = [row for row in participants if row["dataset"] == dataset]
        summary = [row for row in public_summaries if row["dataset"] == dataset]
        checked[table] = check(root, table, group_rows, summary, size, local=False)
    local_summaries = read(root / "data/external_sessions_summary.csv")
    checked["external_sessions"] = check(root, "external_sessions", local, local_summaries, 10, local=True)
    print(f"Passed {sum(checked.values())} accuracy mean ± sample SD cells (Tables II, III, VI).")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent / "current")
    main(parser.parse_args().root)
