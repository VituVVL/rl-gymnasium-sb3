"""Figures comparing the original Taxi with the two modified versions (final stage).

Reads runs/baseline_pipeline/final/<env>_<ALGO>_<config>_seed<N>_1000000/ and
writes PNG files to figures/:

    learning_curves.png    success rate during training, mean +- std over seeds
    success_rate.png       final success rate (deterministic test), mean +- std and each seed
    original_reward.png    final reward measured with the original Taxi rewards

    python plot_results.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FINAL_DIR = ROOT / "runs" / "baseline_pipeline" / "final"
FIGURES_DIR = ROOT / "figures"

ENVIRONMENTS = {
    "original": "Original",
    "modified_k": "Modificado K\n(stranded + ilegais −1)",
    "modified_d": "Modificado D\n(sem penalização de combustível)",
}
# (algorithm, config, label); default configs are drawn dashed / hatched
RUNS = [
    ("DQN", "default", "DQN (por defeito)"),
    ("DQN", "exploration_05", "DQN (exploration_fraction=0.5)"),
    ("PPO", "default", "PPO (por defeito)"),
    ("PPO", "entropy_030", "PPO (ent_coef=0.3)"),
    ("A2C", "default", "A2C (por defeito)"),
]
# Same hues as the analysis notebooks, darkened to sit in the readable
# lightness band on a black background (checked for colour-blind separation).
COLOURS = {"DQN": "#00b060", "PPO": "#ee7000", "A2C": "#a074e8"}
TEXT = "#e6e6e6"
MUTED = "#9a9a9a"
CURVE_STEPS = np.arange(0, 1_000_001, 50_000)


def run_dirs(env, algorithm, config):
    return sorted(FINAL_DIR.glob(f"{env}_{algorithm}_{config}_seed*_1000000"))


def load_summaries():
    rows = [pd.read_csv(d / "summary.csv") for d in FINAL_DIR.glob("*_seed*_1000000")
            if (d / "summary.csv").exists()]
    summaries = pd.concat(rows, ignore_index=True)
    # Runs made before the original reward was recorded: in the original
    # environment the reward is the original reward.
    summaries["mean_original_reward"] = summaries["mean_original_reward"].fillna(summaries["mean_reward"])
    return summaries


def load_curves(env, algorithm, config):
    curves = []
    for d in run_dirs(env, algorithm, config):
        curve = pd.read_csv(d / "learning_curve.csv")
        curves.append(curve[curve["timesteps"].isin(CURVE_STEPS)].set_index("timesteps")["success_rate"])
    return pd.concat(curves, axis=1)


def style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.grid": True, "grid.alpha": 0.15, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
    })


def plot_learning_curves():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, (env, title) in zip(axes, ENVIRONMENTS.items()):
        for algorithm, config, label in RUNS:
            curves = load_curves(env, algorithm, config)
            mean, std = curves.mean(axis=1), curves.std(axis=1)
            x = curves.index / 1000
            colour = COLOURS[algorithm]
            ax.plot(x, mean, color=colour, linewidth=2,
                    linestyle="--" if config == "default" else "-", label=label)
            ax.fill_between(x, (mean - std).clip(0), (mean + std).clip(upper=100),
                            color=colour, alpha=0.12, linewidth=0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Passos de treino (milhares)")
        ax.set_ylim(-2, 102)
    axes[0].set_ylabel("Taxa de sucesso (%)")
    n_seeds = load_curves("original", "DQN", "default").shape[1]
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"Taxa de sucesso durante o treino (avaliação a cada 50k passos, 100 episódios; "
                 f"média ± desvio entre {n_seeds} seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    return fig


def grouped_bars(summaries, column, ylabel, title, value_format):
    fig, ax = plt.subplots(figsize=(14, 5.8))
    width = 0.16
    group_x = np.arange(len(ENVIRONMENTS))
    for i, (algorithm, config, label) in enumerate(RUNS):
        x = group_x + (i - (len(RUNS) - 1) / 2) * width
        means, stds = [], []
        for j, env in enumerate(ENVIRONMENTS):
            values = summaries.query("environment == @env and algorithm == @algorithm "
                                     "and config == @config")[column].to_numpy()
            means.append(values.mean())
            stds.append(values.std(ddof=1))
            # each seed as a dot, spread a little so they do not overlap
            jitter = np.linspace(-width * 0.25, width * 0.25, len(values))
            ax.scatter(x[j] + jitter, values, s=14, color=TEXT, alpha=0.8, zorder=4, linewidths=0)
        ax.bar(x, means, width * 0.9, color=COLOURS[algorithm], label=label,
               hatch="///" if config == "default" else None, edgecolor="black", linewidth=0.8, zorder=2)
        ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=3, zorder=3)
        # value label beyond the end of the error bar, so it does not hide it
        for xi, m, s in zip(x, means, np.nan_to_num(stds)):
            up = m >= 0
            ax.annotate(value_format(m), (xi, m + s if up else m - s), xytext=(0, 4 if up else -13),
                        textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(group_x, list(ENVIRONMENTS.values()))
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=10)
    fig.tight_layout()
    return fig


def main():
    style()
    FIGURES_DIR.mkdir(exist_ok=True)
    summaries = load_summaries()
    n_seeds = summaries.groupby(["environment", "algorithm", "config"]).size()
    print("Seeds per environment/configuration:", sorted(set(n_seeds)))

    figures = {
        "learning_curves.png": plot_learning_curves(),
        "success_rate.png": grouped_bars(
            summaries, "success_rate", "Taxa de sucesso (%)",
            f"Taxa de sucesso final (teste determinístico, 1000 episódios; barras = média ± desvio, "
            f"pontos = cada uma das {n_seeds.max()} seeds)", lambda v: f"{v:.0f}%"),
        "original_reward.png": grouped_bars(
            summaries, "mean_original_reward", "Recompensa média por episódio",
            "Recompensa final medida com as recompensas do Taxi original "
            "(−1 por passo, +20 entrega, −10 apanhar/largar ilegal)", lambda v: f"{v:.0f}"),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES_DIR / name, dpi=200)
        plt.close(fig)
        print("Saved", FIGURES_DIR / name)


if __name__ == "__main__":
    main()
