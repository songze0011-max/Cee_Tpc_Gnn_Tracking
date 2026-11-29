"""Compare edge thresholds on the checkpoint's validation events."""

import argparse
import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from data_preprocessing import staged_output
from .evaluate_tracks import format_rate, read_hits, read_split, track_metrics


def validation_csv(truth_path, validation_path, event_ids):
    with truth_path.open(newline="") as source, validation_path.open("w", newline="") as output:
        rows = csv.reader(source)
        header = next(rows, [])
        event_col = header.index("event_id")
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(row for row in rows if int(row[event_col]) in event_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_csv", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--evaluate-events", type=Path, default=Path("build/evaluate_events"))
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    args = parser.parse_args()
    if not all(0 <= value <= 1 for value in args.thresholds):
        parser.error("Thresholds must be between 0 and 1")
    inputs = (args.truth_csv, args.checkpoint, args.split_csv, args.evaluate_events)
    if args.output_csv.resolve() in {path.resolve() for path in inputs}:
        parser.error("The output CSV path must differ from the inputs")

    results = []
    try:
        events = set(read_split(args.split_csv, "validation").index)
        with TemporaryDirectory() as tmp:
            validation = Path(tmp) / "validation.csv"
            predictions = Path(tmp) / "tracks.csv"
            validation_csv(args.truth_csv, validation, events)
            print(f"Validation events: {len(events):,}", flush=True)
            for threshold in args.thresholds:
                subprocess.run([args.evaluate_events.resolve(), validation, args.checkpoint, predictions, str(threshold)],
                               check=True, stdout=subprocess.DEVNULL)
                hits = read_hits(validation, predictions, args.split_csv, "validation")
                metrics = track_metrics(hits)
                results.append({"threshold": threshold, **metrics})
                print(f"{threshold:g}  efficiency={format_rate(metrics['efficiency'])}  "
                      f"merging={format_rate(metrics['merging_rate'])}  splitting={format_rate(metrics['splitting_rate'])}",
                      flush=True)
        with staged_output(args.output_csv) as output, output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"Results: {args.output_csv}")


if __name__ == "__main__":
    main()
