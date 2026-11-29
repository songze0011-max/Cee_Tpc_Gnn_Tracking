"""Plot track efficiency and purity versus the edge-score cut and select a balanced cut."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter


def read_scan(path):
    scan = pd.read_csv(path).sort_values("threshold")
    rates = ["threshold", "efficiency", "purity"]
    if scan.empty or scan["threshold"].duplicated().any():
        raise ValueError("The scan must contain unique thresholds")
    if scan["events"].nunique() != 1 or scan["truth_tracks"].nunique() != 1:
        raise ValueError("All thresholds must be evaluated on the same validation sample")
    no_tracks = scan["reco_tracks"].eq(0)
    if scan["purity"].isna().ne(no_tracks).any():
        raise ValueError("Purity is undefined only when there are no eligible reconstructed tracks")
    for column in rates:
        values = scan.loc[~no_tracks, column] if column == "purity" else scan[column]
        if not values.between(0, 1).all():
            raise ValueError(f"{column} must contain fractions between 0 and 1")
    total = scan["efficiency"] + scan["purity"]
    scan["balanced_score"] = 2 * scan["efficiency"] * scan["purity"] / total.mask(total.eq(0), 1)
    candidates = scan[~no_tracks]
    if candidates.empty:
        raise ValueError("The scan contains no eligible reconstructed tracks at any threshold")
    ranked = candidates.sort_values(["balanced_score", "efficiency", "threshold"],
                                    ascending=[False, False, True])
    return scan, ranked.iloc[0]


def plot_scan(scan, selected, prefix):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    cut = selected["threshold"]
    curves = (("purity", "Mean track purity", "#35558A"), ("efficiency", "Tracking efficiency", "#B95A20"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.30), layout="constrained")
    for ax in axes:
        for column, label, color in curves:
            ax.plot(scan["threshold"], scan[column], label=label, color=color, linewidth=1.65)
            ax.scatter(cut, selected[column], color=color, edgecolor="white", linewidth=0.6, s=33, zorder=4)
        ax.axvline(cut, color="#555555", linestyle="--", linewidth=0.9, label=f"Selected cut ({cut:.3f})")
        ax.set_xlabel("Cut on model score")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", color="#DFE2E6", linewidth=0.6)
        ax.set_axisbelow(True)

    axes[0].set_title("Full threshold scan", loc="left", fontweight="bold")
    axes[0].set(xlim=(0, 1), ylim=(0, 1.015), ylabel="Track performance")
    axes[1].set_title("Near the selected cut", loc="left", fontweight="bold")
    left, right = max(0, cut - 0.038), min(1, cut + 0.038)
    nearby = scan.loc[scan["threshold"].between(left, right), ["efficiency", "purity"]]
    if len(nearby) < 3:
        nearby_points = scan.loc[(scan["threshold"] - cut).abs().nsmallest(3).index]
        left = max(0, nearby_points["threshold"].min() - 0.003)
        right = min(1, nearby_points["threshold"].max() + 0.003)
        nearby = nearby_points[["efficiency", "purity"]]
    low, high = nearby.min().min(), nearby.max().max()
    padding = max(0.001, (high - low) * 0.08)
    axes[1].set(xlim=(left, right), ylim=(max(-0.003, low - padding), min(1.005, high + padding)))
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    axes[1].yaxis.set_major_locator(MaxNLocator(5))
    events = int(scan["events"].iloc[0])
    fig.suptitle(f"CEE TPC validation · {events:,} events", fontsize=11, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(f"{prefix}.{suffix}", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_csv", type=Path)
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    try:
        scan, selected = read_scan(args.scan_csv)
        plot_scan(scan, selected, args.output_prefix)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    peak = scan.loc[scan["purity"].notna()].sort_values(["efficiency", "purity"], ascending=False).iloc[[0]]
    reference = scan[scan["threshold"].eq(0.900)]
    overview = pd.concat([selected.to_frame().T, peak, reference]).drop_duplicates("threshold")
    columns = ["threshold", "efficiency", "purity", "balanced_score", "merging_rate", "splitting_rate", "hit_recall"]
    formatters = {name: "{:.3%}".format for name in columns[1:]}
    formatters["threshold"] = "{:.3f}".format
    print(f"Scanned points: {len(scan)} | Purity undefined: {scan['purity'].isna().sum()}")
    print(f"Selected cut: {selected['threshold']:.3f} (maximum harmonic mean of efficiency and purity)")
    print(overview[columns].to_string(index=False, formatters=formatters))
    print(f"Figures: {args.output_prefix}.pdf, .svg, .png")


if __name__ == "__main__":
    main()
