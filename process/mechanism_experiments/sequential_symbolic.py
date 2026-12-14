"""Illustrative symbolic comparison of independent and persistent noise.

An ideal planner incrementally constructs the independently verified A* path.
At each planning update it can:

* advance one step;
* repeat/stall;
* prematurely emit its current prefix.

The independent model has the same repeat probability after every event. The
persistent model allows a repeat to make another repeat more likely. The
runaway model additionally permits entry into an absorbing stall state. All
models use the same fixed deadline proportional to the A* path length.

This is a diagnostic counterexample, not a cognitive model of the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from analysis.mechanism_experiments.run import GraphData, load_fixed_search_graphs


SEED = 20_260_723
DEADLINE_MULTIPLIER = 3
FAMILIES = ("independent", "persistent", "runaway")
CONDITIONS = {
    "random_naming": {
        "reward": 0.764,
        "success": 0.359,
        "no_path": 0.000,
        "immediate_repeat": 0.044606,
    },
    "names_naming": {
        "reward": 0.638,
        "success": 0.237,
        "no_path": 100 / 898,
        "immediate_repeat": 0.075132,
    },
}
SCALES = {
    "reward": 0.02,
    "success": 0.02,
    "no_path": 0.01,
    "immediate_repeat": 0.01,
}


@dataclass
class StateMass:
    probability: float
    repeat_sum: float
    event_sum: float


def add_state(
    states: dict[tuple[int, int, int], StateMass],
    key: tuple[int, int, int],
    source: StateMass,
    probability: float,
    *,
    repeated: bool,
) -> None:
    if probability <= 0:
        return
    contribution = StateMass(
        probability=source.probability * probability,
        repeat_sum=probability
        * (source.repeat_sum + source.probability * float(repeated)),
        event_sum=probability * (source.event_sum + source.probability),
    )
    existing = states.get(key)
    if existing is None:
        states[key] = contribution
    else:
        existing.probability += contribution.probability
        existing.repeat_sum += contribution.repeat_sum
        existing.event_sum += contribution.event_sum


def graph_process(
    graph: GraphData,
    onset: float,
    continuation: float,
    absorbing_entry: float,
    premature_emit: float,
) -> dict[str, float]:
    path_length = len(graph.path)
    deadline = max(path_length, DEADLINE_MULTIPLIER * path_length)
    reward_prefix = np.array(
        [
            len(graph.rewards.intersection(graph.path[:progress]))
            / len(graph.rewards)
            for progress in range(path_length + 1)
        ]
    )
    states = {(1, 0, 0): StateMass(1.0, 0.0, 0.0)}
    completed_probability = 0.0
    completed_reward = 0.0
    completed_success = 0.0
    completed_repeats = 0.0
    completed_events = 0.0

    for _ in range(deadline):
        next_states: dict[tuple[int, int, int], StateMass] = {}
        for (progress, previous_repeat, absorbed), state in states.items():
            if absorbed:
                add_state(
                    next_states,
                    (progress, 1, 1),
                    state,
                    1.0,
                    repeated=True,
                )
                continue

            repeat_probability = continuation if previous_repeat else onset
            if repeat_probability:
                add_state(
                    next_states,
                    (progress, 1, 1),
                    state,
                    repeat_probability * absorbing_entry,
                    repeated=True,
                )
                add_state(
                    next_states,
                    (progress, 1, 0),
                    state,
                    repeat_probability * (1.0 - absorbing_entry),
                    repeated=True,
                )

            update_probability = 1.0 - repeat_probability
            emit_mass = state.probability * update_probability * premature_emit
            emit_repeats = (
                state.repeat_sum * update_probability * premature_emit
            )
            emit_events = (
                state.event_sum + state.probability
            ) * update_probability * premature_emit
            completed_probability += emit_mass
            completed_reward += emit_mass * reward_prefix[progress]
            completed_repeats += emit_repeats
            completed_events += emit_events

            advance_probability = update_probability * (1.0 - premature_emit)
            next_progress = progress + 1
            if next_progress >= path_length:
                mass = state.probability * advance_probability
                repeats = state.repeat_sum * advance_probability
                events = (
                    state.event_sum + state.probability
                ) * advance_probability
                completed_probability += mass
                completed_reward += mass
                completed_success += mass
                completed_repeats += repeats
                completed_events += events
            else:
                add_state(
                    next_states,
                    (next_progress, 0, 0),
                    state,
                    advance_probability,
                    repeated=False,
                )
        states = next_states
        if not states:
            break

    no_path = sum(state.probability for state in states.values())
    return {
        "reward": completed_reward,
        "success": completed_success,
        "no_path": no_path,
        "immediate_repeat": (
            completed_repeats / completed_events if completed_events else 0.0
        ),
        "mean_completed_events": (
            completed_events / completed_probability
            if completed_probability
            else float(deadline)
        ),
    }


def unpack(family: str, parameters: np.ndarray) -> tuple[float, float, float, float]:
    if family == "independent":
        onset, premature = parameters
        return onset, onset, 0.0, premature
    if family == "persistent":
        onset, continuation, premature = parameters
        return onset, continuation, 0.0, premature
    if family == "runaway":
        onset, continuation, absorbing, premature = parameters
        return onset, continuation, absorbing, premature
    raise ValueError(family)


def evaluate(
    graphs: list[GraphData],
    family: str,
    parameters: np.ndarray,
) -> dict[str, float]:
    values = [
        graph_process(graph, *unpack(family, parameters))
        for graph in graphs
    ]
    return {
        metric: float(np.mean([row[metric] for row in values]))
        for metric in values[0]
    }


def fit_family(
    fit_graphs: list[GraphData],
    evaluation_graphs: list[GraphData],
    family: str,
    target: dict[str, float],
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, float], float]:
    bounds = {
        "independent": [(0.0, 0.95), (0.0, 0.25)],
        "persistent": [(0.0, 0.4), (0.0, 0.999), (0.0, 0.25)],
        "runaway": [
            (0.0, 0.4),
            (0.0, 0.999),
            (0.0, 0.5),
            (0.0, 0.25),
        ],
    }[family]

    def objective(parameters: np.ndarray) -> float:
        predicted = evaluate(fit_graphs, family, parameters)
        return float(
            sum(
                ((predicted[metric] - target[metric]) / SCALES[metric]) ** 2
                for metric in SCALES
            )
        )

    fitted = differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=15,
        popsize=5,
        polish=False,
        workers=1,
        updating="immediate",
        tol=1e-5,
    )
    predicted = evaluate(evaluation_graphs, family, fitted.x)
    full_loss = float(
        sum(
            ((predicted[metric] - target[metric]) / SCALES[metric]) ** 2
            for metric in SCALES
        )
    )
    return fitted.x, predicted, full_loss


def fit_all(graphs: list[GraphData]) -> pd.DataFrame:
    # A path-length-stratified subset makes parameter search inexpensive; the
    # selected parameters are then evaluated and reported on all 90 graphs.
    ordered = sorted(graphs, key=lambda graph: len(graph.path))
    fit_graphs = ordered[::6]
    rows: list[dict] = []
    for condition_index, (condition, target) in enumerate(CONDITIONS.items()):
        for family_index, family in enumerate(FAMILIES):
            parameters, predicted, loss = fit_family(
                fit_graphs,
                graphs,
                family,
                target,
                seed=SEED + condition_index * 10 + family_index,
            )
            onset, continuation, absorbing, premature = unpack(
                family, parameters
            )
            rows.append(
                {
                    "condition": condition,
                    "family": family,
                    "onset_probability": onset,
                    "continuation_probability": continuation,
                    "absorbing_entry_probability": absorbing,
                    "premature_emit_probability": premature,
                    "standardized_sse": loss,
                    **{
                        f"observed_{metric}": target[metric]
                        for metric in SCALES
                    },
                    **{
                        f"predicted_{metric}": predicted[metric]
                        for metric in predicted
                    },
                }
            )
    return pd.DataFrame(rows)


def matched_noise_sweep(graphs: list[GraphData]) -> pd.DataFrame:
    """Hold long-run stall frequency fixed while increasing persistence."""

    rows: list[dict] = []
    stationary_repeat = 0.075
    premature = 0.025
    for continuation in np.linspace(stationary_repeat, 0.99, 30):
        onset = (
            stationary_repeat * (1.0 - continuation)
            / (1.0 - stationary_repeat)
        )
        predicted = evaluate(
            graphs,
            "persistent",
            np.array([onset, continuation, premature]),
        )
        rows.append(
            {
                "stationary_repeat": stationary_repeat,
                "onset_probability": onset,
                "continuation_probability": continuation,
                **predicted,
            }
        )
    return pd.DataFrame(rows)


def make_figure(fits: pd.DataFrame, sweep: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    display = fits[fits["condition"] == "names_naming"].set_index("family")
    metrics = ["reward", "success", "no_path", "immediate_repeat"]
    x = np.arange(len(metrics))
    width = 0.22
    axes[0].bar(
        x - 1.5 * width,
        [display.iloc[0][f"observed_{metric}"] for metric in metrics],
        width,
        color="black",
        label="Observed",
    )
    for index, (family, color) in enumerate(
        zip(FAMILIES, ("#4C78A8", "#F58518", "#54A24B"))
    ):
        axes[0].bar(
            x + (index - 0.5) * width,
            [
                display.loc[family, f"predicted_{metric}"]
                for metric in metrics
            ],
            width,
            color=color,
            label=family.capitalize(),
        )
    axes[0].set_xticks(
        x,
        ["Reward", "Success", "No path", "Immediate\nrepeat"],
    )
    axes[0].set_title("A  Joint fit to names outcomes", loc="left")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(
        sweep["continuation_probability"],
        sweep["no_path"],
        color="#6F4E7C",
        linewidth=2,
    )
    axes[1].axhline(
        CONDITIONS["names_naming"]["no_path"],
        color="#F58518",
        linestyle="--",
        label="Observed names",
    )
    axes[1].set_xlabel("Persistence after a stalled update")
    axes[1].set_ylabel("Deadline-failure probability")
    axes[1].set_title("B  Same average stall rate", loc="left")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "sequential_symbolic.pdf", bbox_inches="tight")
    fig.savefig(
        RESULTS / "sequential_symbolic.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(fits: pd.DataFrame, sweep: pd.DataFrame) -> None:
    lines = [
        "# Sequential symbolic-noise comparison",
        "",
        "This model incrementally constructs the independently verified A* path.",
        f"The deadline is {DEADLINE_MULTIPLIER} times the path length. A planning",
        "event can advance, repeat, or prematurely emit the current prefix.",
        "",
        "The fit targets mean reward, success, explicit no-path rate, and the",
        "immediate-repeat fraction. The models differ only in the temporal",
        "structure of repeats:",
        "",
        "- independent: the repeat probability is history-independent;",
        "- persistent: a previous repeat changes the next repeat probability;",
        "- runaway: persistent repeats can enter an absorbing stall state.",
        "",
        "Parameter search uses a path-length-stratified subset of 15 graphs;",
        "every reported prediction and fit error is evaluated on all 90 graphs.",
        "",
        "## Fits",
        "",
    ]
    for _, row in fits.iterrows():
        lines.append(
            f"- {row['condition']} / {row['family']}: standardized SSE "
            f"{row['standardized_sse']:.2f}; reward "
            f"{row['predicted_reward']:.3f}, success "
            f"{row['predicted_success']:.3f}, no path "
            f"{row['predicted_no_path']:.3f}, immediate repeat "
            f"{row['predicted_immediate_repeat']:.3f}; onset "
            f"{row['onset_probability']:.3f}, continuation "
            f"{row['continuation_probability']:.3f}, absorbing entry "
            f"{row['absorbing_entry_probability']:.3f}, premature emit "
            f"{row['premature_emit_probability']:.3f}."
        )
    maximum_timeout = sweep["no_path"].max()
    at_maximum = sweep.loc[sweep["no_path"].idxmax()]
    lines.extend(
        [
            "",
            "## Matched average-noise sweep",
            "",
            "The sweep fixes the stationary stalled-update rate at .075 and",
            "varies only temporal persistence. Deadline failures rise to "
            f"{maximum_timeout:.3f} at continuation probability "
            f"{at_maximum['continuation_probability']:.3f}, still far below the",
            f"observed names rate of {CONDITIONS['names_naming']['no_path']:.3f}.",
            "Ordinary Markov persistence at the observed average repeat rate is",
            "therefore insufficient; the fitted model needs a qualitatively",
            "separate, near-absorbing runaway state to approach the timeout mass.",
            "",
            "## Interpretation boundary",
            "",
            "This is an existence proof, not mechanism identification. Parameters",
            "are aggregate-fitted and the state space deliberately abstracts away",
            "graph search. All three families fit reward and success poorly, so",
            "none should be presented as the LLM's mechanism. The useful negative",
            "result is that neither independent noise nor ordinary persistence",
            "explains the 11% collapse while preserving the observed completed-trace",
            "repeat rate. A separate runaway regime is required in this model class.",
        ]
    )
    (RESULTS / "sequential_symbolic_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    graphs = load_fixed_search_graphs(ROOT)
    fits = fit_all(graphs)
    sweep = matched_noise_sweep(graphs)
    fits.to_csv(RESULTS / "sequential_symbolic_fits.csv", index=False)
    sweep.to_csv(RESULTS / "sequential_symbolic_sweep.csv", index=False)
    make_figure(fits, sweep)
    write_report(fits, sweep)
    print(f"Wrote sequential symbolic comparison to {RESULTS}")


if __name__ == "__main__":
    main()
