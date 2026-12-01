"""Check the C++ training and prediction commands with synthetic data."""

import argparse
import csv
import math
import subprocess
from collections import Counter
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
        for row in (0, 3, 4)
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
            writer.writerow((10, 0, 300, 0, 0, 0, 0))
        subprocess.run([build / "train", train_file, model, "2.5", "2", "1", manifest], check=True)
        subprocess.run([build / "evaluate_events", new_file, model, result], check=True)
        scores_file = Path(tmp) / "scores.csv"
        subprocess.run([build / "evaluate_events", new_file, model, scores_file, "--edge-scores"], check=True)
        layers = {hit[:3]: hit[3] for hit in hits}
        with scores_file.open(newline="") as handle:
            edges = [tuple(int(edge[column]) for column in ("event_id", "sector", "source_hit_id", "target_hit_id"))
                     for edge in csv.DictReader(handle)]
        assert len(edges) == len(set(edges))
        assert any(layers[e, s, dst] - layers[e, s, src] > 2 for e, s, src, dst in edges)
        assert all(layers[e, s, src] < layers[e, s, dst] for e, s, src, dst in edges)
        assert max(Counter(edge[:3] for edge in edges).values()) <= 2
        timed_result, timings_file = Path(tmp) / "timed_tracks.csv", Path(tmp) / "timings.csv"
        subprocess.run(
            [build / "evaluate_events", new_file, model, timed_result, "--timings", timings_file], check=True
        )
        assert timed_result.read_bytes() == result.read_bytes()
        with timings_file.open(newline="") as handle:
            timing_rows = list(csv.DictReader(handle))
        assert [int(row["event_id"]) for row in timing_rows] == list(range(11))
        assert [int(row["n_hits"]) for row in timing_rows] == [12] * 9 + [13, 1]
        for row in timing_rows:
            for field in ("total_ms", "graph_build_ms", "gnn_ms", "components_ms",
                          "result_copy_wait_ms", "track_assembly_ms"):
                value = float(row[field])
                assert math.isfinite(value) and value >= 0
            assert float(row["total_ms"]) > 0
        for field in ("gnn_ms", "components_ms", "result_copy_wait_ms", "track_assembly_ms"):
            assert float(timing_rows[-1][field]) == 0
        with manifest.open(newline="") as handle:
            split_rows = list(csv.DictReader(handle))
        assert [int(row["event_id"]) for row in split_rows] == list(range(10))
        assert all(row["source_file"] == source_file and row["source_entry"] == row["event_id"] for row in split_rows)
        assert sorted(row["split"] for row in split_rows) == ["test", *(["train"] * 8), "validation"]
        with result.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        actual_ids = {(int(r["event_id"]), int(r["sector"]), int(r["hit_id"])) for r in rows}
        assert len(rows) == len(hits) + 1 and actual_ids == {hit[:3] for hit in hits} | {(10, 0, 300)}
        assert {r["reco_track_id"] for r in rows if r["hit_id"] in {"200", "300"}} == {"-1"}


if __name__ == "__main__":
    main()
