"""Measure sector-level track finding performance from truth and prediction CSVs."""

import argparse

import pandas as pd


HIT_KEY = ["event_id", "sector", "hit_id"]
TRUTH_KEY = ["event_id", "sector", "mc_track_id"]
RECO_KEY = ["event_id", "sector", "reco_track_id"]
SOURCE = ["source_file", "source_entry"]
MIN_HITS = 5
RATE_LABELS = {
    "efficiency": "Tracking efficiency",
    "purity": "Mean track purity",
    "hit_recall": "Mean hit recall",
    "unmatched_rate": "Unmatched reco rate",
    "splitting_rate": "Track splitting rate",
    "merging_rate": "Track merging rate",
}


def read_split(path, name):
    manifest = pd.read_csv(path, dtype=dict.fromkeys(SOURCE, "string"))
    if manifest["event_id"].duplicated().any():
        raise ValueError("Event split file contains duplicate event IDs")
    selected = manifest[manifest["split"].eq(name)].set_index("event_id")
    if selected.empty:
        raise ValueError(f"Event split file has no {name} events")
    return selected


def read_hits(truth_path, predictions_path, split_path, split_name, *, extra_truth_columns=()):
    truth = pd.read_csv(
        truth_path,
        usecols=lambda name: name in [*HIT_KEY, "mc_track_id", *SOURCE, *extra_truth_columns],
        dtype={"mc_track_id": "Int64", **dict.fromkeys(SOURCE, "string")},
    )
    reco = pd.read_csv(predictions_path, usecols=[*HIT_KEY, "reco_track_id"])
    if split_path:
        selected = read_split(split_path, split_name)
        truth = truth[truth["event_id"].isin(selected.index)]
        reco = reco[reco["event_id"].isin(selected.index)]
        if truth["event_id"].nunique() != len(selected):
            raise ValueError(f"Truth CSV is missing events from the {split_name} split")
        for column in SOURCE:
            expected = selected[column].dropna()
            if expected.empty:
                continue
            actual = truth[truth["event_id"].isin(expected.index)]
            if column not in actual or not actual[column].eq(actual["event_id"].map(expected)).fillna(False).all():
                raise ValueError(f"Truth CSV {column} differs from the event split file")

    hits = truth.merge(reco, on=HIT_KEY, how="outer", validate="one_to_one", indicator=True)
    if hits.empty or not hits["_merge"].eq("both").all():
        raise ValueError("Truth and prediction CSVs must contain the same selected hits")
    if hits["reco_track_id"].isna().any():
        raise ValueError("Prediction CSV contains missing reconstructed track IDs")
    return hits


def track_overlaps(hits):
    truth = hits["mc_track_id"].ge(0)
    reco = hits["reco_track_id"].ge(0)
    truth_sizes = hits[truth].groupby(TRUTH_KEY).size().rename("truth_hits")
    reco_sizes = hits[reco].groupby(RECO_KEY).size().rename("reco_hits")
    truth_valid = truth_sizes[truth_sizes.ge(MIN_HITS)]
    reco_valid = reco_sizes[reco_sizes.ge(MIN_HITS)]

    overlaps = (
        hits[truth & reco].groupby([*TRUTH_KEY, "reco_track_id"]).size()
        .rename("shared").reset_index().join(truth_sizes, on=TRUTH_KEY).join(reco_sizes, on=RECO_KEY)
    )
    overlaps["purity"] = overlaps["shared"] / overlaps["reco_hits"]
    overlaps["recall"] = overlaps["shared"] / overlaps["truth_hits"]
    valid = overlaps[overlaps["truth_hits"].ge(MIN_HITS) & overlaps["reco_hits"].ge(MIN_HITS)]
    return truth_valid, reco_valid, overlaps, valid


def matched_overlaps(valid):
    return valid[valid["purity"].gt(0.5) & valid["recall"].gt(0.5)]


def contributing_fragments(valid):
    return valid[valid["shared"].ge(3) & valid["recall"].ge(0.10)].groupby(TRUTH_KEY).size()


def track_metrics(hits):
    truth_valid, reco_valid, overlaps, valid = track_overlaps(hits)
    matched = matched_overlaps(valid)
    split = contributing_fragments(valid).ge(2).sum()
    substantial = valid[valid["shared"].ge(3)]
    merged = substantial[substantial["purity"].ge(0.10)].groupby(RECO_KEY).size().ge(2).sum()
    purity = overlaps.groupby(RECO_KEY)["purity"].max().reindex(reco_valid.index, fill_value=0)
    recall = valid.groupby(TRUTH_KEY)["recall"].max().reindex(truth_valid.index, fill_value=0)

    n_truth, n_reco, n_matched = len(truth_valid), len(reco_valid), len(matched)
    return {
        "events": hits["event_id"].nunique(), "hits": len(hits),
        "truth_tracks": n_truth, "reco_tracks": n_reco, "matched_tracks": n_matched,
        "efficiency": n_matched / n_truth if n_truth else None,
        "purity": purity.sum() / n_reco if n_reco else None,
        "hit_recall": recall.sum() / n_truth if n_truth else None,
        "unmatched_rate": (n_reco - n_matched) / n_reco if n_reco else None,
        "splitting_rate": split / n_truth if n_truth else None,
        "merging_rate": merged / n_reco if n_reco else None,
    }


def format_rate(value):
    return f"{value:.3%}" if value is not None else "N/A"


def report(hits):
    metrics = track_metrics(hits)
    print(f"Events: {metrics['events']:,} | Hits: {metrics['hits']:,}")
    print(f"Truth tracks: {metrics['truth_tracks']:,} | Reconstructed tracks: {metrics['reco_tracks']:,}"
          f" | Matched: {metrics['matched_tracks']:,}")
    for key, label in RATE_LABELS.items():
        print(f"{label}: {format_rate(metrics[key])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_csv", help="Hit CSV with MC track IDs")
    parser.add_argument("predictions_csv", help="Track assignments from evaluate_events")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-file", help="Event split CSV produced by train")
    source.add_argument("--all-events", action="store_true", help="Evaluate all events in truth_csv")
    parser.add_argument("--split", choices=("test", "validation"), help="Event subset (default: test)")
    args = parser.parse_args()
    if args.split and not args.split_file:
        parser.error("--split requires --split-file")
    try:
        report(read_hits(args.truth_csv, args.predictions_csv, args.split_file, args.split or "test"))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
