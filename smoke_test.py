"""Check the C++ training and prediction commands with synthetic data."""

import argparse
import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    build = parser.parse_args().build_dir.resolve()
    header = ("event_id", "sector", "hit_id", "layer", "x", "y", "z")
    hits = [
        (event, sector, sector * 100 + track * 10 + row, row, row, track * 1.2, sector, track)
        for event in range(10)
        for sector in range(2)
        for track in range(2)
        for row in (0, 2, 3)
    ]
    hits.append((9, 2, 200, 0, 0, 0, 2, 0))
    with TemporaryDirectory() as tmp:
        train_file, new_file, model, result, manifest = (
            Path(tmp) / name for name in ("train.csv", "new.csv", "model.pt", "tracks.csv", "event_split.csv")
        )
        source_file = 'mock,"source".root'
        with train_file.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow((*header, "mc_track_id", "source_file", "source_entry"))
            writer.writerows((*hit, source_file, hit[0]) for hit in hits)
        with new_file.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(hit[:-1] for hit in hits)
        subprocess.run([build / "train", train_file, model, "2.5", "2", "1", manifest], check=True)
        subprocess.run([build / "evaluate_events", new_file, model, result], check=True)
        with manifest.open(newline="") as handle:
            split_rows = list(csv.DictReader(handle))
        assert [int(row["event_id"]) for row in split_rows] == list(range(10))
        assert all(row["source_file"] == source_file and row["source_entry"] == row["event_id"] for row in split_rows)
        assert sorted(row["split"] for row in split_rows) == ["test", *(["train"] * 8), "validation"]
        with result.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        actual_ids = {(int(r["event_id"]), int(r["sector"]), int(r["hit_id"])) for r in rows}
        assert len(rows) == len(hits) and actual_ids == {hit[:3] for hit in hits}
        assert next(r for r in rows if r["hit_id"] == "200")["reco_track_id"] == "-1"


if __name__ == "__main__":
    main()
