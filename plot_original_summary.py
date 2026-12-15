"""One-slide summary of the original Taxi results (dark background, presentation colours).

Left and middle: periodic success rate during the pilot (seed 42) for the DQN
exploration fractions and the PPO entropy coefficients. Right: deterministic
test success rate of the five final seeds (43-47) for the selected configurations.

Usage:
    python plot_original_summary.py     # writes figures/original_summary.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PILOT = Path("runs/baseline_pipeline/pilot")
FINAL = Path("runs/baseline_pipeline/final")
OUT = Path("figures/original_summary.png")

BG, TEXT, TITLE, GRID, MUTED = "#000000", "#C2CBD4", "#F7F7F7", "#2A2F36", "#6B7480"
COLOURS = {"DQN": "#00E676", "PPO": "#FF9800", "A2C": "#B388FF"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 12,
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlecolor": TITLE,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
})


def pct(x):
    return f"{x:.1f}".replace(".", ",") + "%"


def curve(algo, config):
    df = pd.read_csv(PILOT / f"original_{algo}_{config}_seed42_1000000" / "learning_curve.csv")
    df = df[df["timesteps"] <= 1_000_000]
    return df["timesteps"] / 1000, df["success_rate"]


def curves_panel(ax, algo, lines, title):
    """lines: (config, end label, highlighted)."""
    for config, label, highlight in lines:
        x, y = curve(algo, config)
        colour = COLOURS[algo] if highlight else MUTED
        ax.plot(x, y, color=colour, lw=2.6 if highlight else 1.6,
                ls="-" if highlight else "--", zorder=3 if highlight else 2)
        if label:
            ax.annotate(label, (x.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=colour if highlight else TEXT, fontsize=11,
                        fontweight="bold" if highlight else "normal")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-3, 105)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xlabel("Passos de treino (milhares)")


fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.55), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.55})

curves_panel(axes[0], "DQN", [("default", "0,1 (defeito)", False), ("exploration_03", "0,3", False),
                              ("exploration_05", "0,5", True)],
             "DQN: fração de exploração")
axes[0].set_ylabel("Taxa de sucesso (%)")

curves_panel(axes[1], "PPO", [("default", None, False), ("entropy_001", None, False), ("entropy_005", None, False),
                              ("entropy_010", "0 a 0,10", False), ("entropy_030", "0,3", True)],
             "PPO: coeficiente de entropia")

# right panel: five final seeds
ax = axes[2]
selected = [("DQN", "exploration_05"), ("PPO", "entropy_030"), ("A2C", "default")]
ticks = []
for i, (algo, config) in enumerate(selected):
    vals = [pd.read_csv(d / "summary.csv")["success_rate"].iloc[0]
            for d in sorted(FINAL.glob(f"original_{algo}_{config}_seed*_1000000"))]
    assert len(vals) == 5, (algo, len(vals))
    xs = i + np.linspace(-0.18, 0.18, len(vals))
    ax.scatter(xs, vals, s=70, color=COLOURS[algo], edgecolor=BG, linewidth=1.5, zorder=3)
    m = float(np.mean(vals))
    ax.hlines(m, i - 0.3, i + 0.3, color=TITLE, lw=2, zorder=4)
    ticks.append(f"{algo}\n{pct(m)}")
ax.set_xticks(range(3), ticks)
ax.set_xlim(-0.55, 2.55)
ax.set_ylim(-3, 105)
ax.grid(axis="x", visible=False)
ax.set_title("Cinco seeds e média", loc="left", fontsize=14, fontweight="bold", pad=10)

for a in axes:
    a.tick_params(length=0)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=220, bbox_inches="tight", pad_inches=0.05)
print(OUT)
