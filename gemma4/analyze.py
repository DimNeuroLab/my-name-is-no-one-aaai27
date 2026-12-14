"""
Numeric-Names comparison in five sizes of Gemma 4.

Reads data/runs.csv (build_runs.py) and writes, to results/:
  condition_contrasts.csv  per condition: Names - Numeric reward difference, 95% CI, Wilcoxon p, Holm p
  pooled_estimates.csv     pooled over the 13 conditions with three units of analysis
Calls no model.

Design: 13 size x mode conditions, label order "sorted rows, sorted neighbours" (SS), three namings:
  Numeric        numeric identifiers (the paper's Numeric condition)
  NamesNumOrder  people names placed in the numbers' order, so only the labels differ from Numeric
  Names          people names sorted alphabetically (the paper's Names condition)
Within each condition only prompt wordings run under all three namings are used.

Statistics: each map (graph) is averaged over the prompts of a condition; namings are compared over the
90 maps (graph-paired). 95% CIs are percentile bootstraps, 10,000 resamples, seed 42.
Pooled estimates:
  A  mean of the 13 condition deltas; bootstrap over conditions
  C  same mean; bootstrap over maps (all conditions share the 90 maps), conditions fixed
  E  crossed random-effects model, delta ~ 1 + (1|map) + (1|condition), REML (needs statsmodels)

    python analyze.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
N_BOOT, SEED = 10_000, 42
CONDITIONS = ["E2B Predict", "E2B CoT", "E2B Thinking", "E4B Predict", "E4B CoT", "E4B Thinking",
              "12B Predict", "12B CoT", "26B MoE Predict", "26B MoE CoT",
              "31B Predict", "31B CoT", "31B Thinking"]
NAMINGS = ["Numeric", "NamesNumOrder", "Names"]
CONTRASTS = {"NamesNumOrder-Numeric": ("NamesNumOrder", "Numeric"),
             "Names-Numeric": ("Names", "Numeric"),
             "NamesNumOrder-Names": ("NamesNumOrder", "Names")}


def load() -> pd.DataFrame:
    t = pd.read_csv(HERE / "data" / "runs.csv")
    t["cond"] = t["size"] + " " + t["mode"]
    t = t[t["cond"].isin(CONDITIONS)]
    keep = []
    for _, g in t.groupby("cond"):
        shared = set.intersection(*[set(g.loc[g["naming"].eq(n), "prompt"]) for n in NAMINGS])
        keep.append(g[g["prompt"].isin(shared)])
    return pd.concat(keep, ignore_index=True)


def bootstrap_ci(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    boots = np.random.default_rng(SEED).choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def wilcoxon_p(diff):
    d = pd.Series(diff, dtype=float).dropna()
    return float(wilcoxon(d, zero_method="zsplit").pvalue) if (d != 0).any() else np.nan


def holm(p):
    p = pd.Series(p, dtype=float)
    out, running = pd.Series(np.nan, index=p.index), 0.0
    valid = p.dropna().sort_values()
    for rank, (i, raw) in enumerate(valid.items()):
        running = max(running, (len(valid) - rank) * raw)
        out[i] = min(running, 1.0)
    return out.values


def main():
    OUT.mkdir(exist_ok=True)
    runs = load()
    print(len(runs), "runs")
    mm = runs.groupby(["cond", "TrialID", "naming"])["reward"].mean().unstack("naming")
    maps = sorted(runs["TrialID"].unique())
    rng = np.random.default_rng(SEED)
    map_draws = rng.integers(0, len(maps), size=(N_BOOT, len(maps)))

    per_cond, pooled = [], []
    for cname, (tr, rf) in CONTRASTS.items():
        d = (mm[tr] - mm[rf]).rename("d").reset_index()
        D = d.pivot(index="TrialID", columns="cond", values="d").reindex(index=maps, columns=CONDITIONS)
        rows = []
        for cond in CONDITIONS:
            g = runs[runs["cond"] == cond]
            T, R = g[g["naming"] == tr], g[g["naming"] == rf]
            diff = D[cond].dropna()
            lo, hi = bootstrap_ci(diff.values)
            rows.append(dict(contrast=cname, condition=cond, prompts=g["prompt"].nunique(), n_maps=len(diff),
                             reward_ref=mm.loc[cond, rf].mean(), reward_treat=mm.loc[cond, tr].mean(),
                             delta=diff.mean(), ci_lo=lo, ci_hi=hi, p=wilcoxon_p(diff),
                             no_path_ref=int(R["no_path"].sum()), no_path_treat=int(T["no_path"].sum()),
                             n_runs_ref=len(R), n_runs_treat=len(T)))
        rows = pd.DataFrame(rows)
        rows.insert(rows.columns.get_loc("p") + 1, "p_holm", holm(rows["p"].values))
        per_cond.append(rows)

        cond_delta = D.mean(axis=0)
        lower, higher = int((cond_delta < 0).sum()), int((cond_delta > 0).sum())
        lo, hi = bootstrap_ci(cond_delta.values)
        pooled.append(dict(contrast=cname, unit="A conditions (bootstrap over 13 conditions)",
                           estimate=cond_delta.mean(), ci_lo=lo, ci_hi=hi, conditions_lower=lower,
                           conditions_higher=higher))
        Dv = D.values
        boots = np.array([np.nanmean(np.nanmean(Dv[idx], axis=0)) for idx in map_draws])
        pooled.append(dict(contrast=cname, unit="C maps (bootstrap over 90 maps, conditions fixed)",
                           estimate=np.nanmean(np.nanmean(Dv, axis=0)), ci_lo=np.percentile(boots, 2.5),
                           ci_hi=np.percentile(boots, 97.5), conditions_lower=lower, conditions_higher=higher))
        try:
            import statsmodels.formula.api as smf
        except ImportError:
            print("statsmodels not installed: skipping the mixed model (E)")
            continue
        dd = d.dropna().copy()
        dd["grp"] = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("d ~ 1", dd, groups="grp", re_formula="0",
                              vc_formula={"map": "0 + C(TrialID)", "cond": "0 + C(cond)"}).fit(reml=True,
                                                                                                method="lbfgs")
        assert fit.converged, "mixed model did not converge"
        b, se = fit.fe_params["Intercept"], fit.bse_fe["Intercept"]
        pooled.append(dict(contrast=cname, unit="E crossed mixed model (1|map)+(1|condition)", estimate=b,
                           ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se, conditions_lower=lower,
                           conditions_higher=higher))

    per_cond = pd.concat(per_cond, ignore_index=True)
    pooled = pd.DataFrame(pooled)
    per_cond.round(4).to_csv(OUT / "condition_contrasts.csv", index=False)
    pooled.round(4).to_csv(OUT / "pooled_estimates.csv", index=False)
    pd.set_option("display.width", 200)
    print(pooled.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
