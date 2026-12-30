"""Aggregate-only local reports. No per-example predictions or raw signals."""
import json
import os
from pathlib import Path
from statistics import mean, stdev

from .study import CONFIG

DESIGNS = {"E01": "Unseen participant", "E02": "Half target", "E03": "Within participant"}
METHODS = {"neural_accuracy": "Meta adapter", "baseline_accuracy": "Linear SVM"}


def summarize(rows, count):
    if count < 2 or len(rows) != count * len(DESIGNS):
        raise ValueError("Incomplete fold set")
    summary = {}
    targets = None
    for design in DESIGNS:
        group = sorted((r for r in rows if r["experiment"] == design), key=lambda r: r["fold"])
        if [r["fold"] for r in group] != list(range(1, count + 1)):
            raise ValueError("Missing or repeated fold")
        current = [r["target"] for r in group]
        if len(set(current)) != count or (targets is not None and current != targets):
            raise ValueError("Target order must match across designs")
        targets = current
        summary[design] = {}
        for method in METHODS:
            scores = [r[method] for r in group]
            if any(r["n"] <= 0 for r in group) or any(not 0 <= v <= 1 for v in scores):
                raise ValueError("Invalid denominator or accuracy")
            summary[design][method] = {"mean": mean(scores), "sample_sd": stdev(scores)}
    return summary


def report_path(name):
    root = Path(os.environ["UTAH_RESULTS_ROOT"])
    if not root.is_absolute() or not root.is_dir() or root.resolve().is_relative_to(CONFIG.parent):
        raise ValueError("Use an existing absolute results directory outside the checkout")
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("Use a simple run ID, not a path")
    path = root / (name + ".json")
    if path.is_symlink():
        raise ValueError("Refusing linked report")
    return path


def save_report(name, report):
    path = report_path(name)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    return path


def plot_report(report):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if report["schema_version"] != 1:
        raise ValueError("Unsupported report schema")
    rows = report["folds"]
    count = report["folds_per_experiment"]
    summary = summarize(rows, count)
    if summary != report["summary"]:
        raise ValueError("Stored summary does not match fold scores")
    fig, axes = plt.subplots(1, len(DESIGNS), figsize=(12, 4), sharey=True, layout="constrained")
    bounds = [s["mean"] + sign * s["sample_sd"] for d in summary.values()
              for s in d.values() for sign in (-1, 1)]
    limits = (min(0, min(bounds)) - .03, max(1, max(bounds)) + .03)
    for ax, (design, title) in zip(axes, DESIGNS.items()):
        group = sorted((r for r in rows if r["experiment"] == design), key=lambda r: r["fold"])
        for row in group:
            ax.plot([row["fold"]] * 2, [row[m] for m in METHODS], color="0.8", zorder=1)
        for (key, label), color, marker, shift in zip(
                METHODS.items(), ("#006764", "#b74b12"), ("o", "s"), (-.08, .08)):
            if key == "baseline_accuracy":
                label = report.get("baseline_name", label)
            ax.scatter([r["fold"] for r in group], [r[key] for r in group],
                       color=color, marker=marker, label=label, zorder=2)
            stats = summary[design][key]
            ax.errorbar(count + 1 + shift, stats["mean"], yerr=stats["sample_sd"],
                        fmt=marker, color=color, capsize=4)
        ax.set_xticks(list(range(1, count + 2)),
                      [f"F{r['fold']}\nn={r['n']}" for r in group] + ["Mean\n+/- SD"])
        ax.set(title=f"{design} | {title}", ylim=limits)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel(f"Accuracy ({report['unit']})")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return fig
