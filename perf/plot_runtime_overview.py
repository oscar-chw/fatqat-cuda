"""Render the README benchmark figure from the two recorded comparisons."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#1a6280"
ORANGE = "#a94f25"
INK = "#152b38"
GRID = "#dce6eb"


def read_rows(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))["rows"]


def plot_cuda(axis):
    rows = read_rows("scaling-r14.json")
    for workload, label, color, marker in (
        ("sv_observable", "Observable", BLUE, "o"),
        ("sv_state", "Full state", ORANGE, "s"),
    ):
        measured = sorted(
            (
                row
                for row in rows
                if row["workload"] == workload and row["qubits"] >= 24
            ),
            key=lambda row: row["qubits"],
        )
        axis.plot(
            [row["qubits"] for row in measured],
            [row["numba"]["median_ms"] / row["cuda"]["median_ms"] for row in measured],
            label=label,
            color=color,
            marker=marker,
            markersize=5,
        )
    axis.set(
        xlabel="Qubits",
        ylabel="Speedup over 32-thread Numba (×)",
        xticks=(24, 26, 28),
        ylim=(0, 24),
    )
    axis.grid(axis="y", color=GRID)
    axis.legend(loc="center right", frameon=False)


def plot_metal(axis):
    rows = read_rows("metal-check.json")
    workload_labels = {
        "qft": "QFT",
        "adder": "Adder",
        "qaoa": "QAOA",
        "clifford_t": "Clifford+T",
    }
    axis.axvline(1, color="#748892", linestyle="--", linewidth=1)
    for width, offset, color, marker in (
        (24, -0.10, BLUE, "o"),
        (26, 0.10, ORANGE, "s"),
    ):
        measured = {row["workload"]: row for row in rows if row["qubits"] == width}
        axis.scatter(
            [
                measured[name]["speedup_over_numba"]["metal_adaptive"]
                for name in workload_labels
            ],
            [position + offset for position in range(len(workload_labels))],
            marker=marker,
            s=34,
            color=color,
            label=f"{width} qubits",
            zorder=3,
        )
    axis.set(
        xlabel="Speedup over Numba alone (×)",
        xlim=(0.96, 1.61),
        ylim=(3.55, -0.55),
        xticks=(1, 1.2, 1.4, 1.6),
        yticks=range(len(workload_labels)),
        yticklabels=list(workload_labels.values()),
    )
    axis.grid(axis="x", color=GRID)
    axis.legend(loc="upper right", frameon=False)


def main():
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "fatqat-runtime-overview",
        }
    )
    figure, axes = plt.subplots(ncols=2, figsize=(8.25, 3.15))
    figure.subplots_adjust(left=0.093, right=0.97, top=0.83, bottom=0.19, wspace=0.45)
    for axis, title in zip(axes, ("NVIDIA CUDA", "Apple Metal + CPU"), strict=True):
        axis.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    plot_cuda(axes[0])
    plot_metal(axes[1])
    output = ROOT / "docs/assets/runtime-benchmarks.svg"
    figure.savefig(output, metadata={"Date": None})
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
