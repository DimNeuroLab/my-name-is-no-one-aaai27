"""
Regenerate the Figure 2 performance boxplot with short x-labels.

Rebuilds the figure from the persisted combined_df.csv (all standard/reasoning
models, humans, random agent) plus a freshly loaded GPT-4.1 CoT *names* relabel
distribution, which is drawn as the hatched box. Strategy is encoded by color
(see legend), so the x-tick labels carry the model name only; the names relabel
keeps a "(Names)" tag since color alone does not distinguish it from CoT.

Run from the analysis/ directory:  ../.venv/bin/python regen_performance_boxplot.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from experiment.experiment_utils import (  # noqa: E402
    ExperimentVariations, Model, CoTStrategy, GraphNaming,
    GraphDescriptionOrder, TaskDescriptionID,
)
from experiment.utils.results_loader import load_analysis  # noqa: E402
from experiment.task.analysis.analysis_metrics import Metrics  # noqa: E402

import paper_style as _ps  # noqa: E402
from paper_style import (  # noqa: E402
    STRATEGY_EDGE_COLOR, short_model_label,
    load_paper_config, apply_style_from_config, figsize_fixed_width_cm,
)

METRIC = "percentage_total_rewards_collected_in_valid_segment"
SUCCESS = Metrics.task_completed_successfully
NAMES_STRAT = "CoT_Names"          # sentinel strategy for the hatched relabel box
NAMES_MODEL = "gpt-4.1 (names)"    # sentinel model key (already date-stripped)
NAMES_COLOR = STRATEGY_EDGE_COLOR["CoT"]

cfg = load_paper_config()
apply_style_from_config(cfg)

# --- Data: 12 standard boxes from the cached frame, minus best/worst subject ---
combined_df = pd.read_csv("data/combined_df.csv")
combined_df = combined_df[~combined_df["model"].isin(["best subj", "worst subj"])].copy()
combined_df[METRIC] = pd.to_numeric(combined_df[METRIC], errors="coerce")
combined_df[SUCCESS] = pd.to_numeric(combined_df[SUCCESS], errors="coerce")

# The cached frame drops the random agent's success column; restore it per trial.
_rag = pd.read_csv(_root / "results/random-agent/random_agent/path_analysis_results.csv")
_rag_succ = pd.to_numeric(_rag[SUCCESS], errors="coerce").groupby(_rag["TrialID"]).mean()
_mask = combined_df["model"] == "random agent"
combined_df.loc[_mask, SUCCESS] = combined_df.loc[_mask, "TrialID"].map(_rag_succ).values

# --- GPT-4.1 CoT names relabel: load and average over prompt variants per trial ---
ev = ExperimentVariations(
    models=[Model.GPT41], strategies=[CoTStrategy],
    graph_namings=[GraphNaming.NAMES_NAMING],
    graph_description_orders=[GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES],
    task_desc_ids=TaskDescriptionID.all(),
).get_variations()
names_df = load_analysis(ev)
names_df[METRIC] = pd.to_numeric(names_df[METRIC], errors="coerce")
names_df[SUCCESS] = names_df[SUCCESS].astype(float)
_ng = names_df.groupby("TrialID")
names_avg = (
    _ng[METRIC].mean().reset_index()
    .merge(_ng[SUCCESS].mean().reset_index(), on="TrialID")
    .assign(model=NAMES_MODEL, strategy=NAMES_STRAT)
)
combined_df = pd.concat([combined_df, names_avg], ignore_index=True)

# --- Ordering: by success rate, tie-break by mean reward (higher to the right) ---
_cg = combined_df.groupby(["model", "strategy"])
stats = pd.DataFrame({
    "success_rate": _cg[SUCCESS].mean(),
    "reward_mean": _cg[METRIC].mean(),
}).reset_index()
stats["success_rate"] = stats["success_rate"].fillna(0)
stats = stats.sort_values(["success_rate", "reward_mean"], ascending=[True, True])
ordered_pairs = list(zip(stats["model"], stats["strategy"]))

# --- Short display labels: model name only (color encodes strategy) ------------
display_name_map = {
    "random agent": "Random",
    "llama4": "Llama 4",
    "llama3": "Llama 3",
    "gpt-4.1": "GPT-4.1",
    "gpt-4o": "GPT-4o",
    "gpt-5-mini": "GPT-5-mini",
    "o3": "o3",
    "all subjs": "Humans",
    NAMES_MODEL: "GPT-4.1 (Names)",
}

def label_for(model):
    key = short_model_label(model).lower()
    return display_name_map.get(key, short_model_label(model))

# --- Figure -------------------------------------------------------------------
width_cm = _ps.fig_width_from_config(cfg, width_key="textwidth", fraction=1.0) * 2.54
H_CM = width_cm / 2.15  # a touch shorter than before; labels are now short
fig, ax = plt.subplots(
    figsize=figsize_fixed_width_cm(cfg, width_key="textwidth", height_cm=H_CM, fraction=1.0),
    dpi=int(cfg.get("display_dpi", 110)),
)
plt.subplots_adjust(bottom=0.20, top=0.82, left=0.08, right=0.98)

perc_by_pos = []
for i, (model, strategy) in enumerate(ordered_pairs, start=1):
    sub = combined_df[(combined_df["model"] == model) & (combined_df["strategy"] == strategy)]
    vals = sub[METRIC].dropna()
    perc_by_pos.append((i, sub[SUCCESS].mean()))

    is_names = strategy == NAMES_STRAT
    outline = NAMES_COLOR if is_names else STRATEGY_EDGE_COLOR.get(strategy, "#000000")
    boxprops = dict(
        facecolor=("#FBE9E7" if is_names else "white"),
        linewidth=1.6, edgecolor=outline,
        hatch=("////" if is_names else None),
    )
    ax.boxplot(
        vals, positions=[i], widths=0.32, patch_artist=True,
        showfliers=True, showmeans=True, meanline=True,
        boxprops=boxprops,
        whiskerprops=dict(color=outline, linewidth=1.4),
        capprops=dict(color=outline, linewidth=1.4),
        medianprops=dict(color=outline, linewidth=1.6),
        flierprops=dict(marker="o", markersize=2, markerfacecolor="gray", markeredgecolor="none"),
        meanprops=dict(linestyle=(0, (1, 1)), color=outline, linewidth=2),
    )

positions = list(range(1, len(ordered_pairs) + 1))
labels_display = [label_for(m) for (m, _) in ordered_pairs]
ax.set_xticks(positions)
ax.set_xticklabels(labels_display, rotation=30, ha="right", rotation_mode="anchor", color="black")
tick_fs = mpl.rcParams.get("xtick.labelsize", float(cfg.get("base_font_size_pt", 10)))
ax.tick_params(axis="x", which="major", pad=2, length=0, labelsize=tick_fs * 0.92)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_xlabel("")

# Success-rate badges below the axis
y_low, y_high = ax.get_ylim()
new_low = y_low - 8
top_legend_space = 10
ax.set_ylim(new_low, y_high + top_legend_space)
total_range = (y_high + top_legend_space - new_low)
badge_y = new_low + total_range * 0.055
for x, perc in perc_by_pos:
    ax.text(
        x, badge_y, f"{perc:.2f}", ha="center", va="center",
        fontsize=tick_fs * 0.92, color="black",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="black", linewidth=0.8),
        clip_on=False, zorder=3,
    )

ax.yaxis.grid(True, linestyle=":", alpha=0.5)
ax.xaxis.grid(False)
for name, spine in ax.spines.items():
    spine.set_visible(name in ("left", "bottom"))
    if name in ("left", "bottom"):
        spine.set_color("black"); spine.set_linewidth(1)
ax.set_ylabel("Rewards Collected (% of Total)", labelpad=6)

# Legends: colors (+ hatched relabel) on top, line styles bottom-right
base = float(cfg.get("base_font_size_pt", 10))
legend_order = ["Random", "Predict", "Chain of Thought", "Human", "Reasoning"]
color_handles = [
    Rectangle((0, 0), 1.8, 0.6, facecolor=STRATEGY_EDGE_COLOR[s], edgecolor="none", label=s)
    for s in legend_order if s in STRATEGY_EDGE_COLOR
]
color_handles.append(
    Rectangle((0, 0), 1.8, 0.6, facecolor="#FBE9E7", edgecolor=NAMES_COLOR,
              hatch="////", linewidth=0.8, label="CoT, Names relabel")
)
legend_colors = ax.legend(
    handles=color_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
    borderaxespad=0.20, ncol=len(color_handles), frameon=True,
    facecolor="white", edgecolor="none", fontsize=base * 0.66,
    handlelength=1.6, handleheight=0.6, columnspacing=0.6, labelspacing=0.20,
)
ax.add_artist(legend_colors)

style_handles = [
    Line2D([0], [0], color="black", linewidth=1.6, linestyle="-", label="Median"),
    Line2D([0], [0], color="black", linewidth=1.5, linestyle=(0, (1, 1)), label="Mean"),
    FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.20", facecolor="white",
                   edgecolor="black", linewidth=0.8, label="% of Success"),
]
ax.legend(
    handles=style_handles, loc="lower right", bbox_to_anchor=(0.99, 0.15),
    borderaxespad=0.25, ncol=1, frameon=True, fontsize=base * 0.68,
    handlelength=1.8, handleheight=0.8, columnspacing=0.5, labelspacing=0.25,
)

out_dir = Path("plots") / "1_performance"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "performance_boxplot.pdf"
try:
    fig.tight_layout(pad=0.01)
except Exception:
    pass
fig.savefig(out_path, format="pdf", dpi=int(cfg.get("savefig_dpi", 300)),
            bbox_inches="tight", pad_inches=0.02)
print(f"Saved {out_path}")

# Copy into the LaTeX build tree
latex_fig = _root / "AAAI_CoT_Latex" / "Figures" / "performance_boxplot.pdf"
if latex_fig.parent.exists():
    import shutil
    shutil.copyfile(out_path, latex_fig)
    print(f"Copied to {latex_fig}")
