"""Plot the original five algorithms and an expanded comparison from the trial CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
ORIGINAL = {
    # CSV algorithm: (legend label, color, marker, line style)
    "SigmoidPlayer": ("Sigmoid", "tab:blue", "o", "-"),
    "LRPlayer": ("Logistic Regression", "tab:orange", "X", "--"),
    "MLPPlayer": ("MLP", "tab:green", "s", ":"),
    "LinearFunctionPlayer": ("Linear", "tab:red", "P", "-."),
    "Player": ("KNN", "tab:purple", "D", "-."),
}
ADDITIONAL = {
    "BayesianLRPlayer": ("Bayesian Logistic Regression", "#006d77", "^", "-"),
    "GaussianProcessPlayer": ("Gaussian Process (RBF)", "#a33b75", "v", "--"),
}


def read_trials(path):
    groups = defaultdict(list)
    excluded = 0
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            algorithm = row["algorithm"]
            if algorithm not in ORIGINAL and algorithm not in ADDITIONAL:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            distance = float(row["dist"])
            # Overlapping or reversed signal bounds do not define a gap size.
            if distance < 0:
                print(f"Excluded {algorithm} at {row['threshold']}: "
                      f"dist={distance:g}, seed={row.get('seed', 'unknown')}")
                excluded += 1
                continue
            groups[algorithm, float(row["threshold"])].append(distance)
    if not groups:
        raise ValueError(f"No nonnegative distances in {path}")
    return groups, excluded


def mean_and_margin(values):
    """Mean and pointwise 95% Student's t confidence interval half-width."""
    if not values:
        return np.nan, np.nan
    n = len(values)
    margin = t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return np.mean(values), margin


def draw_panel(ax, groups, styles):
    thresholds = sorted({threshold for _, threshold in groups})
    for algorithm, (label, color, marker, style) in styles.items():
        # Missing combinations are gaps, not zero-sized regions.
        stats = [mean_and_margin(groups.get((algorithm, x), [])) for x in thresholds]
        means, margins = np.asarray(stats).T
        if np.isnan(means).all():
            continue
        ax.plot(thresholds, means, label=label, color=color, linestyle=style,
                marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
        ax.fill_between(thresholds, means - margins, means + margins, color=color, alpha=0.18)

    ax.set_xlabel("Threshold")
    ax.set_xticks(thresholds)
    ax.set_axisbelow(True)
    ax.grid(color="#cbd1d6", linewidth=0.7)
    ax.legend(title="Algorithm", loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)


def save_plot(groups, excluded, panels, path):
    fig = Figure(figsize=(10 if len(panels) == 1 else 14, 5.7), layout="constrained")
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    fig.suptitle("Vagueness Region Size vs. Threshold", fontsize=15)
    axes[0].set_ylabel("Vagueness Region Size (dist)")
    for ax, styles in zip(axes, panels):
        draw_panel(ax, groups, styles)
    note = "Points show trial means; shading shows 95% confidence intervals."
    if excluded:
        note += f"  Excluded {excluded} negative distances from the CSV."
    fig.supxlabel(note, fontsize=9, color="#49535d")
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "results_vagueness.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE.parents[1] / "Figures")
    args = parser.parse_args()
    groups, excluded = read_trials(args.csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    algorithms = {name for name, _ in groups}
    panels = [styles for styles in (ORIGINAL, ADDITIONAL) if algorithms.intersection(styles)]
    if ORIGINAL.keys() & algorithms:
        save_plot(groups, excluded, [ORIGINAL], args.output_dir / "Vagueness-region-size-csv.png")
    if ADDITIONAL.keys() & algorithms:
        save_plot(groups, excluded, panels, args.output_dir / "Vagueness-region-size-all.png")


if __name__ == "__main__":
    main()
