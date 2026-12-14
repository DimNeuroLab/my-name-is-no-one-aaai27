import os
import re
import yaml
import seaborn as sns
import matplotlib as mpl
from pathlib import Path
from typing import Dict, Tuple, Optional
from matplotlib.patches import FancyBboxPatch

# Strategy palette (consistent across the paper)
STRATEGY_EDGE_COLOR = {
    "Predict":   "#3498DB",  # blue
    "CoT":       "#E1503F",  # red-orange
    "Chain of Thought": "#E1503F",  # alias for CoT
    "Reasoning": "#27AE60",  # green
    "Human":     "#E79F0E",  # amber
    "Random":    "#8E44AD",  # purple
}

# Matplotlib marker codes so legend and x-label icons match exactly
STRATEGY_SYMBOL_MAP = {
    "Predict":   "o",   # circle
    "CoT":       "s",   # square
    "Chain of Thought": "s",  # alias for CoT
    "Reasoning": "^",   # triangle
    "Human":     "D",   # diamond
    "Random":    "*",   # star
}


def short_model_label(m: object) -> str:
    """Strip trailing -YYYY-MM-DD from model labels (e.g., gpt-4o-2024-08-06 → gpt-4o)."""
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", str(m))


def strategy_color(name: str) -> str:
    return STRATEGY_EDGE_COLOR.get(str(name), "#333333")


# def apply_paper_style() -> None:
#     """Apply consistent rcParams and theme for figures in the paper."""
#     sns.set_theme(style="whitegrid")
#     mpl.rcParams.update({
#         # Fonts
#         "font.size": 13,
#         "axes.labelsize": 18,
#         "axes.titlesize": 18,
#         "xtick.labelsize": 16,
#         "ytick.labelsize": 16,
#         # Grid & axes
#         "axes.edgecolor": "black",
#         "axes.linewidth": 1.0,
#         "grid.color": "#999999",
#         "grid.linestyle": "--",
#         "grid.alpha": 0.4,
#         # Boxplot/boxen aesthetics
#         "boxplot.flierprops.marker": "o",
#         "boxplot.flierprops.markersize": 3,
#     })


# def build_strategy_legend_handles():
#     """Convenience: legend handles for strategies plus success badge entry."""
#     import matplotlib.pyplot as plt
#     handles = []
#     for strategy, color in STRATEGY_EDGE_COLOR.items():
#         m = STRATEGY_SYMBOL_MAP.get(strategy, "o")
#         handle = plt.Line2D(
#             [0], [0], marker=m, color="w", label=strategy,
#             markerfacecolor=color, markeredgecolor=color, markersize=8, linestyle="None"
#         )
#         handles.append(handle)
#     handles.append(
#         FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.3",
#                        facecolor="white", edgecolor="black", linewidth=1.3,
#                        label="Percentage of Success")
#     )
#     return handles


# ------------------------------
# LaTeX-aware sizing and styling
# ------------------------------

_DEFAULT_CONFIG_PATH = Path(__file__).with_name("paper_config.yaml")


def load_paper_config(config_path: Optional[str] = None) -> Dict:
    """Load YAML plotting config.

    Args:
        config_path: Path to yaml; defaults to analysis/paper_config.yaml.
    Returns:
        dict with sizing/typography settings.
    """
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def pt_to_in(points: float) -> float:
    """Convert TeX points to inches (1 in = 72.27 pt)."""
    return float(points) / 72.27


def cm_to_in(cm: float) -> float:
    """Convert centimeters to inches (1 in = 2.54 cm)."""
    return float(cm) / 2.54


def figure_size(
    width_pt: float,
    fraction: float = 1.0,
    subplots: Tuple[int, int] = (1, 1),
    height_ratio: float = 0.62,
) -> Tuple[float, float]:
    """Compute figure size in inches from LaTeX width in points.

    Args:
        width_pt: LaTeX width (e.g., textwidth or columnwidth) in pt.
        fraction: Fraction of the width for the figure (0–1).
        subplots: Grid shape (rows, cols) to scale height.
        height_ratio: Height = width * height_ratio.

    Returns:
        (width_in, height_in)
    """
    width_in = pt_to_in(width_pt) * fraction
    rows, cols = subplots
    height_in = width_in * height_ratio * (rows / cols)
    return width_in, height_in


def apply_style_from_config(config: Optional[Dict] = None) -> Dict:
    """Apply matplotlib/seaborn rcParams using config.

    Args:
        config: dict loaded via load_paper_config(). If None, loads default.
    Returns:
        The config dict used.
    """
    cfg = config or load_paper_config()

    # Typography
    family = cfg.get("font_family", "serif")
    serif = cfg.get("font_serif", [])
    sans = cfg.get("font_sans_serif", [])
    usetex = bool(cfg.get("usetex", False))

    base = float(cfg.get("base_font_size_pt", 10))
    title_scale = float(cfg.get("title_scale", 1.8))
    label_scale = float(cfg.get("label_scale", 1.6))
    tick_scale = float(cfg.get("tick_scale", cfg.get("_tick_scale", 1.4)))
    legend_scale = float(cfg.get("legend_scale", 1.4))

    sns.set_theme(style="whitegrid")
    mpl.rcParams.update({
        # Fonts
        "font.family": family,
        "font.serif": serif,
        "font.sans-serif": sans,
        "text.usetex": usetex,
        "font.size": base,
        "axes.labelsize": base * label_scale,
        "axes.titlesize": base * title_scale,
        "xtick.labelsize": base * tick_scale,
        "ytick.labelsize": base * tick_scale,
        "legend.fontsize": base * legend_scale,
        # Grid & axes
        "axes.edgecolor": "black",
        "axes.linewidth": 1.0,
        "grid.color": "#999999",
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
        # Saving
        "savefig.dpi": int(cfg.get("savefig_dpi", 300)),
        # Boxplot aesthetics
        "boxplot.flierprops.marker": "o",
        "boxplot.flierprops.markersize": 3,
    })
    return cfg


def get_width_pt(cfg: Dict, key: str = "textwidth") -> float:
    """Lookup width (in pt) from config using 'textwidth' or 'columnwidth'."""
    if key == "textwidth":
        return float(cfg.get("textwidth_pt"))
    if key == "columnwidth":
        return float(cfg.get("columnwidth_pt"))
    raise KeyError(f"Unknown width key: {key}")


def figsize_from_config(
    cfg: Optional[Dict] = None,
    width_key: str = "textwidth",
    fraction: float = 1.0,
    subplots: Tuple[int, int] = (1, 1),
) -> Tuple[float, float]:
    """Convenience: compute figsize using the YAML config."""
    cfg = cfg or load_paper_config()
    width_pt = get_width_pt(cfg, width_key)
    return figure_size(
        width_pt=width_pt,
        fraction=fraction,
        subplots=subplots,
        height_ratio=float(cfg.get("height_ratio", 0.62)),
    )


def fig_width_from_config(
    cfg: Optional[Dict] = None,
    width_key: str = "columnwidth",
    fraction: float = 1.0,
) -> float:
    """Return only the figure width in inches using the YAML config.

    Use this when the width must match LaTeX column/text width, and the height
    will be set manually per-figure.
    """
    cfg = cfg or load_paper_config()
    width_pt = get_width_pt(cfg, width_key)
    return pt_to_in(width_pt) * fraction


def figsize_fixed_width(
    cfg: Optional[Dict] = None,
    width_key: str = "columnwidth",
    height_in: float = 3.0,
    fraction: float = 1.0,
) -> Tuple[float, float]:
    """Convenience: return (width_in, height_in) with width fixed by LaTeX.

    Args:
        cfg: YAML config dict or None to load default.
        width_key: "columnwidth" or "textwidth".
        height_in: Desired figure height in inches (manual control).
        fraction: Fraction of the LaTeX width to use.
    """
    w = fig_width_from_config(cfg, width_key=width_key, fraction=fraction)
    return (w, float(height_in))


def figsize_fixed_width_cm(
    cfg: Optional[Dict] = None,
    width_key: str = "columnwidth",
    height_cm: float = 10.0,
    fraction: float = 1.0,
) -> Tuple[float, float]:
    """Return (width_in, height_in) with width fixed by LaTeX and height in cm.

    This provides a simple interface for papers: select column or text width,
    set height in centimeters.
    """
    w = fig_width_from_config(cfg, width_key=width_key, fraction=fraction)
    h = cm_to_in(height_cm)
    return (w, h)
