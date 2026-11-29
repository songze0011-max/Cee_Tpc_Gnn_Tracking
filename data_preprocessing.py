"""Export CEE TPC hits from ROOT to CSV."""

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def staged_output(path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def root_events(path, tree_name, include_truth, max_events):
    import ROOT

    file = ROOT.TFile.Open(str(path), "READ")
    if not file or file.IsZombie():
        raise ValueError(f"Cannot open ROOT file: {path}")
    try:
        tree = file.Get(tree_name)
        if not tree or not tree.InheritsFrom("TTree"):
            raise ValueError(f"{path} has no tree named {tree_name}")

        tree.SetBranchStatus("*", 0)
        tree.SetBranchStatus("CeeTpcHit", 1)
        fields = ["fSector", "fLayer", "fX", "fY", "fZ"]
        if include_truth:
            fields.append("MCTrackID")
        leaves = []
        for field in fields:
            name = f"CeeTpcHit.{field}"
            branch = tree.GetBranch(name)
            if not branch or not branch.GetListOfLeaves().GetEntries():
                raise ValueError(f"{path}: missing {name}")
            tree.SetBranchStatus(name, 1)
            leaves.append(branch.GetListOfLeaves().At(0))

        entries = tree.GetEntries()
        if max_events is not None:
            entries = min(max_events, entries)
        for entry in range(entries):
            if tree.GetEntry(entry) <= 0:
                raise ValueError(f"{path}: could not read entry {entry}")
            count = leaves[0].GetNdata()
            if any(leaf.GetNdata() != count for leaf in leaves):
                raise ValueError(f"{path}: inconsistent hit fields in entry {entry}")
            hits = []
            for hit_id in range(count):
                sector, row, x, y, z, *truth = [leaf.GetValue(hit_id) for leaf in leaves]
                hits.append((int(sector), hit_id, int(row), x, y, z, int(truth[0]) if truth else ""))
            yield entry, hits
    finally:
        file.Close()


def main():
    parser = argparse.ArgumentParser(description="Export split CeeTpcHit branches to a hit CSV")
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--tree", default="ceesim")
    parser.add_argument("--truth", action="store_true", help="Read MCTrackID from simulation")
    parser.add_argument("--max-events", type=int, help="Limit per input file")
    args = parser.parse_args()
    if args.max_events is not None and args.max_events < 1:
        parser.error("--max-events must be positive")
    if args.output.resolve() in {path.resolve() for path in args.inputs}:
        parser.error("the output must be different from the ROOT inputs")

    event_id = 0
    with staged_output(args.output) as output, output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("event_id", "sector", "hit_id", "layer", "x", "y", "z", "mc_track_id",
                         "source_file", "source_entry"))
        for path in args.inputs:
            path = path.resolve()
            for entry, hits in root_events(path, args.tree, args.truth, args.max_events):
                writer.writerows((event_id, *hit, str(path), entry) for hit in hits)
                event_id += 1
    print(f"Read {event_id} ROOT entries. Hit table: {args.output}")


if __name__ == "__main__":
    main()
