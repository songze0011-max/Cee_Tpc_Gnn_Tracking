"""Inspect scores of true candidate edges crossing reconstructed fragments."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data_preprocessing import staged_output
from .evaluate_tracks import HIT_KEY, TRUTH_KEY, read_hits, track_overlaps
from .scan_thresholds import validation_csv


def crossing_edges(scores, hits, cases, threshold):
    sector_key = ["event_id", "sector"]
    for side in ("source", "target"):
        fields = hits[[*HIT_KEY, "mc_track_id", "layer", "reco_track_id"]]
        fields = fields.rename(columns={name: f"{side}_{name}" for name in fields if name not in sector_key})
        scores = scores.merge(fields, on=[*sector_key, f"{side}_hit_id"], how="left", validate="many_to_one")
        if scores[f"{side}_reco_track_id"].isna().any():
            raise ValueError("Edge score CSV refers to a hit missing from the predictions")

    same_reco = scores["source_reco_track_id"].eq(scores["target_reco_track_id"])
    connected = same_reco & scores["source_reco_track_id"].ge(0)
    if (scores["score"].ge(threshold) & ~connected).any():
        raise ValueError("Predictions disagree with edges retained at the supplied threshold")
    same_truth = scores["source_mc_track_id"].eq(scores["target_mc_track_id"])
    edges = scores[same_truth & ~same_reco].rename(columns={"source_mc_track_id": "mc_track_id"})
    edges = edges.merge(cases[TRUTH_KEY], on=TRUTH_KEY, how="inner", validate="many_to_one")

    _, _, _, overlaps = track_overlaps(hits)
    large = overlaps[overlaps["shared"].ge(3) & overlaps["recall"].ge(0.10)]
    fragments = pd.MultiIndex.from_frame(large[[*TRUTH_KEY, "reco_track_id"]])
    edges["direct"] = True
    for side in ("source", "target"):
        endpoint = pd.MultiIndex.from_frame(edges[[*TRUTH_KEY, f"{side}_reco_track_id"]])
        edges["direct"] &= endpoint.isin(fragments)
    edges["row_step"] = edges["target_layer"] - edges["source_layer"]
    return edges[[*TRUTH_KEY, "source_hit_id", "target_hit_id", "source_layer", "target_layer", "row_step",
                  "source_reco_track_id", "target_reco_track_id", "direct", "score"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_csv", type=Path)
    parser.add_argument("predictions_csv", type=Path)
    parser.add_argument("cases_csv", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--events", type=int, nargs="+", help="Limit audit to the given event IDs")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--lower", type=float, default=0.65)
    parser.add_argument("--evaluate-events", type=Path, default=Path("build/evaluate_events"))
    args = parser.parse_args()
    if not 0 <= args.lower < args.threshold <= 1:
        parser.error("Thresholds must satisfy 0 <= lower < threshold <= 1")
    inputs = (args.truth_csv, args.predictions_csv, args.cases_csv, args.checkpoint, args.evaluate_events)
    if args.output_csv.resolve() in {path.resolve() for path in inputs}:
        parser.error("The output CSV path must differ from the inputs")

    try:
        cases = pd.read_csv(args.cases_csv)
        cases = cases[cases["matched_baseline"] & ~cases["matched_candidate"]].copy()
        if args.events is not None:
            cases = cases[cases["event_id"].isin(args.events)]
            if set(cases["event_id"]) != set(args.events):
                raise ValueError("Some requested events have no cases that changed from matched to unmatched")
        if cases.empty:
            raise ValueError("No cases changed from matched to unmatched")

        with TemporaryDirectory() as tmp:
            truth, predictions, scores = (Path(tmp) / f"{name}.csv" for name in ("truth", "predictions", "scores"))
            events = set(cases["event_id"])
            validation_csv(args.truth_csv, truth, events)
            validation_csv(args.predictions_csv, predictions, events)
            hits = read_hits(truth, predictions, None, "validation", extra_truth_columns=("layer",))
            if set(hits["event_id"]) != events:
                raise ValueError("Some selected events are missing from the hit CSV")
            subprocess.run([args.evaluate_events.resolve(), truth, args.checkpoint, scores, "--edge-scores"], check=True)
            edges = crossing_edges(pd.read_csv(scores), hits, cases, args.threshold)

        edges = edges.sort_values([*TRUTH_KEY, "direct", "score"], ascending=[True, True, True, False, False])
        with staged_output(args.output_csv) as output:
            edges.to_csv(output, index=False)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    edges["in_band"] = edges["score"].ge(args.lower)
    direct = edges[edges["direct"]]
    summary = (cases.set_index(TRUTH_KEY)[["truth_hits"]]
               .join(edges.groupby(TRUTH_KEY)["score"].max().rename("best_crossing"))
               .join(direct.groupby(TRUTH_KEY).agg(best_direct=("score", "max"), direct_in_band=("in_band", "sum"))))
    summary["direct_in_band"] = summary["direct_in_band"].fillna(0).astype(int)
    print(f"Band: [{args.lower:g}, {args.threshold:g})")
    print(summary.to_string(float_format="{:.4f}".format, na_rep="none"))
    print(f"Crossing true edges: {args.output_csv}")


if __name__ == "__main__":
    main()
