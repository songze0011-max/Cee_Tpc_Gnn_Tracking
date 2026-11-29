"""Compare track fragmentation between two predictions on validation events."""

import argparse
from pathlib import Path

import pandas as pd

from data_preprocessing import staged_output
from .evaluate_tracks import (
    TRUTH_KEY,
    contributing_fragments,
    matched_overlaps,
    read_hits,
    track_overlaps,
)


def describe_splits(before, after):
    truth_sizes, _, _, baseline_overlaps = track_overlaps(before)
    _, _, _, candidate_overlaps = track_overlaps(after)
    details = truth_sizes.to_frame()
    for label, overlaps in (("baseline", baseline_overlaps), ("candidate", candidate_overlaps)):
        details[f"fragments_{label}"] = contributing_fragments(overlaps).reindex(details.index, fill_value=0)
        details[f"matched_{label}"] = details.index.isin(matched_overlaps(overlaps).set_index(TRUTH_KEY).index)

    rows = before.loc[before["mc_track_id"].ge(0), [*TRUTH_KEY, "layer"]]
    if rows["layer"].isna().any():
        raise ValueError("Truth CSV contains missing pad rows")
    rows = rows.drop_duplicates().sort_values([*TRUTH_KEY, "layer"])
    rows["row_step"] = rows.groupby(TRUTH_KEY)["layer"].diff()
    details["max_row_step"] = rows.groupby(TRUTH_KEY)["row_step"].max().reindex(details.index).fillna(0).astype(int)

    sector_key = ["event_id", "sector"]
    occupancy = before.groupby(sector_key).size().rename("sector_hits")
    details = details.reset_index().join(occupancy, on=sector_key)
    high_occupancy = occupancy.quantile(0.75)
    details["hit_count_group"] = pd.cut(details["truth_hits"], [4, 9, 19, 39, float("inf")],
                                        labels=["5-9", "10-19", "20-39", "40+"])
    details["row_gap_group"] = pd.cut(details["max_row_step"], [-1, 1, 2, float("inf")],
                                      labels=["no missing rows", "one missing row", "two or more missing rows"])
    details["high_occupancy"] = details["sector_hits"].ge(high_occupancy)
    details["split_baseline"] = details["fragments_baseline"].ge(2)
    details["split_candidate"] = details["fragments_candidate"].ge(2)
    details["newly_split"] = details["split_candidate"] & ~details["split_baseline"]
    return details, high_occupancy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_csv", type=Path)
    parser.add_argument("baseline_tracks", type=Path)
    parser.add_argument("candidate_tracks", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    inputs = (args.truth_csv, args.baseline_tracks, args.candidate_tracks, args.split_csv)
    if args.output_csv.resolve() in {path.resolve() for path in inputs}:
        parser.error("The output CSV path must differ from the inputs")

    try:
        before = read_hits(args.truth_csv, args.baseline_tracks, args.split_csv, "validation",
                           extra_truth_columns=("layer",))
        after = read_hits(args.truth_csv, args.candidate_tracks, args.split_csv, "validation")
        details, high_occupancy = describe_splits(before, after)
        newly_split = details[details["newly_split"]]
        with staged_output(args.output_csv) as output:
            newly_split.to_csv(output, index=False)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

    print(f"Validation events: {before['event_id'].nunique():,} | Eligible truth tracks: {len(details):,}")
    resolved = details["split_baseline"] & ~details["split_candidate"]
    print(f"Newly split: {len(newly_split):,} | Previously split: {resolved.sum():,} no longer split")
    transitions = newly_split.groupby(["matched_baseline", "matched_candidate"]).size()
    print("New splits by match status (baseline, candidate):")
    print(transitions.to_string() if len(transitions) else "None")
    print(f"\nHigh occupancy: at least {high_occupancy:g} hits in the event sector")
    for group in ("hit_count_group", "row_gap_group", "high_occupancy"):
        summary = details.groupby(group, observed=True)["newly_split"].agg(
            eligible_tracks="size", newly_split="sum", new_split_rate="mean",
        )
        print(summary.to_string(formatters={"new_split_rate": "{:.2%}".format}))
        print()
    print(f"New split cases: {args.output_csv}")


if __name__ == "__main__":
    main()
