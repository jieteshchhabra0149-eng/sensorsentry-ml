"""Render a selected frozen SensorSentry report; never modify its JSON/model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import SOURCE_SHA256

METHODS = ["robust_mad", "cross_sensor_hgb"]
SPLITS = ["validation", "test"]
METRIC_LIMITS = {"f1": 1.0, "false_alerts_per_144_negative": 144.0}
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")

def read_report(results: Path):
    """Validate the fields plotted and their source/protocol identifiers."""
    report = json.loads((results / "metrics.json").read_text())
    if not isinstance(report, dict):
        raise ValueError("Expected one SensorSentry JSON report")
    if report.get("source_archive_sha256") != SOURCE_SHA256:
        raise ValueError("Report source digest differs from the frozen benchmark")
    if report.get("protocol_sha256") != hashlib.sha256(PROTOCOL.read_bytes()).hexdigest():
        raise ValueError("Report protocol digest differs from the frozen benchmark")
    for split in SPLITS:
        for method in METHODS:
            for key, maximum in METRIC_LIMITS.items():
                try:
                    value = report[split][method][key]
                except (KeyError, TypeError) as exc:
                    raise ValueError(f"Missing plotted metric: {split}/{method}/{key}") from exc
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not 0 <= value <= maximum):
                    raise ValueError(f"Invalid plotted metric: {split}/{method}/{key}")
    return report

def render(results: Path, output: Path | None = None):
    out = output if output is not None else results / "diagnostic_transfer.png"
    # Exclusive create below also closes the race between this check and write.
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output image already exists: {out}; choose a fresh path")
    d = read_report(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    try:
        pos = np.arange(2); width = .33
        for ax, key, title in zip(axes, METRIC_LIMITS,
                ["Pointwise F1 (higher is better)", "False alerts per 144 negative samples"]):
            for i, m in enumerate(METHODS):
                vals = [d[s][m][key] for s in SPLITS]
                b = ax.bar(pos+(i-.5)*width, vals, width, color=["#345995", "#E58C38"][i],
                    label=["Robust median/MAD", "Peer HGB residual"][i])
                ax.bar_label(b, fmt="%.2f", padding=3, fontsize=9)
            ax.set_xticks(pos, ["Validation", "Later test"])
            ax.set_title(title, fontsize=11)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(.82 if key == "f1" else 52, ax.get_ylim()[1]))
        axes[0].legend(loc="upper right", fontsize=8)
        fig.suptitle("SensorSentry | Simulated faults on observed building temperatures",
                    fontsize=13, fontweight="bold")
        fig.supxlabel("Thresholds fixed on validation; no test tuning. UCI Appliances Energy Prediction (Candanedo, 2017).", fontsize=8)
        with out.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=160)
    finally:
        plt.close(fig)
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("reproduced"), help="Report directory (default: reproduced)")
    parser.add_argument("--output", type=Path, help="Fresh PNG path (default: selected report directory/diagnostic_transfer.png)")
    args = parser.parse_args()
    print(f"Rendered {render(args.results, args.output)}")
