#!/usr/bin/env python3
"""Verify the submitted M1-M7 and fixed-plan countermodel archive."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "countermodels" / "bounded_search"
FIXED = ROOT / "countermodels" / "fixed_plan" / "results"
checks: list[str] = []


def require(relative: str) -> Path:
    path = ROOT / relative
    if not path.is_file():
        raise AssertionError(f"missing required file: {relative}")
    checks.append(f"present {relative}")
    return path


def close(name: str, actual: float, expected: float, tol: float = 1e-6) -> None:
    if not math.isfinite(float(actual)) or abs(float(actual) - expected) > tol:
        raise AssertionError(f"{name}: expected {expected} +/- {tol}, got {actual}")
    checks.append(f"{name}={float(actual):.9g}")


def main() -> int:
    required = [
        "countermodels/bounded_search/source/M1/outcome_level_simulations.py",
        "countermodels/bounded_search/source/M2/run_mechanism_simulations.py",
        "countermodels/bounded_search/source/M3/fit_joint_mechanisms.py",
        "countermodels/bounded_search/source/M4/fit_representation_transform.py",
        "countermodels/bounded_search/source/M5/fit_representation_transform_both_noisy.py",
        "countermodels/bounded_search/source/M6/dynamic_bounded_mechanisms.py",
        "countermodels/bounded_search/source/M7/heldout_mechanism_validation.py",
        "countermodels/fixed_plan/run.py",
        "countermodels/fixed_plan/audit.py",
    ]
    for path in required:
        require(path)

    m1 = pd.read_csv(BASE / "results/M1/model_comparison.csv")
    r = m1[m1["family"].eq("combined")].iloc[0]
    close("M1 no path", r["no_path"], 0.11373873873873874, 1e-12)
    close("M1 reward", r["reward_all"], 0.635267634809411, 1e-12)
    close("M1 completed reward", r["reward_completed"], 0.7167949932792337, 1e-12)
    close("M1 success", r["success"], 0.2713963963963964, 1e-12)

    m3 = pd.read_csv(BASE / "results/M3/final_ranking.csv").sort_values("rank").iloc[0]
    close("M3 reward percent", m3.reward_mean, 64.435185, 1e-6)
    close("M3 no path", m3.no_path_rate, 0.077778, 1e-6)

    m4 = pd.read_csv(BASE / "results/M4/final_ranking.csv").sort_values("rank").iloc[0]
    close("M4 Numeric reward percent", m4.before_reward_mean, 76.22619047619047, 1e-10)
    close("M4 Names reward percent", m4.after_reward_mean, 63.32605820105821, 1e-10)
    close("M4 completed reward change", m4.delta_reward_completed_mean, -4.984375, 1e-12)
    close("M4 no-path change", m4.delta_no_path_rate, 0.1111111111111111, 1e-12)
    close("M4 graph correlation", m4.rho_after_vs_before, 0.46590207429603475, 1e-12)

    m5 = pd.read_csv(BASE / "results/M5/final_ranking.csv").sort_values("rank").iloc[0]
    close("M5 Numeric reward percent", m5.before_reward_mean, 76.32671957671958, 1e-10)
    close("M5 Names reward percent", m5.after_reward_mean, 61.91997354497354, 1e-10)
    close("M5 Numeric no path", m5.before_no_path_rate, 0.0055555555555555, 1e-12)
    close("M5 Names no path", m5.after_no_path_rate, 0.1129629629629629, 1e-12)
    close("M5 graph correlation", m5.rho_after_vs_before, 0.3848546440184368, 1e-12)

    m6 = pd.read_csv(BASE / "results/M6/aggregate_ranking.csv").iloc[0]
    close("M6 best aggregate reward", m6.reward, 0.4428483245149911, 1e-12)
    close("M6 best aggregate success", m6.success, 0.05185185185185184, 1e-12)
    m6cv = pd.read_csv(BASE / "results/M6/cv_summary.csv")
    r = m6cv[(m6cv.model.eq("selected_new_mechanism")) & (m6cv.metric.eq("reward"))].iloc[0]
    close("M6 reward held-out R2", r.r2, -0.9385560070119636, 1e-12)

    m7 = pd.read_csv(BASE / "results/M7/cv_summary.csv")
    r = m7[(m7.model.eq("selected_mechanism")) & (m7.metric.eq("reward"))].iloc[0]
    close("M7 reward MAE", r.mae_mean, 0.2557238095238095, 1e-12)
    close("M7 reward R2", r.r2_mean, -2.457540774083577, 1e-12)

    fixed = pd.read_csv(FIXED / "symbolic_cv_metrics.csv")
    r = fixed[(fixed.mechanism.eq("truncate")) & (fixed.naming.eq("names_naming"))].iloc[0]
    close("fixed-plan Names reward rho", r.reward_spearman_rho, 0.440794, 1e-6)
    close("fixed-plan Names hard-graph AUC", r.hard_graph_auc, 0.752525, 1e-6)

    print(f"PASS: {len(checks)} countermodel archive checks")
    for item in checks:
        print(f"  {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
