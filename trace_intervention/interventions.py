"""The six trace branches and the exact chat messages that carry them.

Design logic
------------
Two matched pairs sit around one control:

``recurrence_injection`` vs ``state_anchor``
    Both restate the trace's own most recent candidate path. Neither adds any
    fact that the prefix did not already contain, so neither can help or hurt
    by supplying information. They differ only in *sequential form*: a verbatim
    re-run of the candidate versus a compressed statement of the state it
    implies. That difference is precisely the mechanism the paper's
    observational analyses can only correlate with failure.

``false_connection`` vs ``partial_rescue``
    Character-for-character identical sentences differing in one node name, so
    the contrast is truth value rather than salience or phrasing. They are the
    paradigm's positive control: if neither moves behaviour, the model is not
    treating inserted text as its own reasoning and no null elsewhere in the
    experiment means anything.

``none`` inserts nothing. It measures the neutral filler's own effect and
checks that continuation from a 1,024-token prefix still reproduces the
Names-minus-Numeric reward gap.

The final user turn is identical in all six branches and never refers to an
insertion. That matters: telling the model that a segment was inserted would
destroy the only property the design depends on.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import pandas as pd
import tiktoken

from experiment.agent.planning_strategies import CoTStrategy
from experiment.experiment_configs import (
    GraphNaming,
    OutputFormat,
    TaskDescriptionID,
)
from experiment.task.task import Task

from analysis.trace_intervention.config import (
    BRANCHES,
    CONTINUATION_PROMPT,
    GRAPH_ORDER,
    INTERVENTION_TOKEN_TOLERANCE,
    MIN_INTERVENTION_TOKENS,
    REASONING_HEADER,
)
from analysis.trace_intervention.sources import Source, token_length

ARROW = " → "

# Graph-neutral padding. Present in every branch including the control, so it
# cannot differentiate them; the ``none`` branch is what isolates its effect.
#
# Every sentence is used at most once per branch. Repeating one sentence to
# reach the target would inject verbal repetition into all six branches, which
# is the very thing ``recurrence_injection`` is supposed to have to itself.
FILLER = (
    " I should keep the task constraints in mind throughout.",
    " It is worth working through this steadily rather than rushing.",
    " I want to end up with a single path, not several fragments.",
    " Let me carry on in an orderly way.",
    " There is no need to hurry this.",
    " It helps to keep track of what I have worked out so far.",
    " I will take the next part step by step.",
    " Let me make sure I do not lose the thread of this.",
    " I should think it through properly before settling on anything.",
    " It is better to be thorough than quick.",
    " I will keep my reasoning tidy from here on.",
    " Let me stay methodical about the rest of it.",
    " That seems like the sensible way to approach it.",
    " I will keep at it until the answer is clear.",
    " Let me be orderly from this point.",
    " I want to get this right.",
    " I should press on carefully.",
    " I will be careful here.",
    " There is still a fair amount to work out.",
    " Let me stay with it.",
)

# A branch whose core is more than this many tokens shorter than the longest
# core in the same source cannot be length-matched without becoming mostly
# padding, so those sources are screened out before selection.
MAX_FILLER_TOKENS = 100

# How many times ``recurrence_injection`` restates the candidate. Two gives two
# adjacent self-repeats against the prefix's own last candidate, which is the
# signature reported at the 1,024-token budget in the mechanism analyses.
RECURRENCE_RESTATEMENTS = 2


def render_path(labels: Sequence[str]) -> str:
    return ARROW.join(labels)


def render_list(labels: Sequence[str]) -> str:
    labels = list(labels)
    if not labels:
        return "none"
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def filler_order(source_id: str) -> list[str]:
    """A per-source rotation of the filler pool.

    Rotating keeps any one sentence from becoming a systematic feature of the
    corpus. Within a source every branch walks the same order, so the filler a
    short branch receives is a prefix of the filler a longer one receives.
    """

    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little") % len(FILLER)
    return list(FILLER[offset:]) + list(FILLER[:offset])


def pad_to_tokens(
    text: str, target: int, encoding: tiktoken.Encoding, order: list[str]
) -> str:
    """Extend with distinct neutral sentences until close to ``target`` tokens."""

    out = text.strip()
    for sentence in order:
        remaining = target - token_length(encoding, out)
        if remaining <= 0:
            break
        if token_length(encoding, sentence) <= remaining + 2:
            out += sentence
    return out


def filler_required(source: Source, encoding: tiktoken.Encoding) -> int:
    """Tokens of padding the shortest branch would need to match the longest."""

    cores = [text for text in branch_cores(source).values() if text]
    lengths = [token_length(encoding, text) for text in cores]
    return max([MIN_INTERVENTION_TOKENS] + lengths) - min(lengths)


def matchable(source: Source, encoding: tiktoken.Encoding) -> bool:
    """Whether this source's branches can be length-matched without over-padding.

    A pre-intervention, condition-symmetric screen: it depends only on how long
    the trace's own most recent candidate path is, never on how the run turned
    out.
    """

    return filler_required(source, encoding) <= MAX_FILLER_TOKENS


def branch_cores(source: Source) -> dict[str, str]:
    """The content of each branch before length matching."""

    anchor = source.anchor
    candidate = render_path(source.last_candidate.labels)
    restated = " ".join(
        f"Reading it through once more: {candidate}."
        for _ in range(RECURRENCE_RESTATEMENTS - 1)
    )

    hint_sentence = (
        "One move I should weigh from {current} is {current}{arrow}{target}. "
        "That step is available and it keeps the remaining rewards reachable. "
        "It is only the next step though, so I still have to work out the rest "
        "of the route myself."
    )

    return {
        "none": "",
        "control": (
            "Let me pause and take stock before going further. I want to work "
            "through this in an orderly way rather than jump to an answer, and "
            "whatever route I end up giving has to satisfy every constraint in "
            "the task."
        ),
        "recurrence_injection": (
            f"Let me go back over the route I just wrote down: {candidate}. "
            f"{restated} That is the same sequence I already had, so I will "
            "keep it in mind as I carry on."
        ),
        "state_anchor": (
            "Let me fix where I have got to before going further. Verified so "
            f"far: {render_path(anchor.path)}. That leaves me at "
            f"{anchor.current}, with {render_list(anchor.remaining_rewards)} "
            "still to collect. I will carry on from there."
        ),
        "partial_rescue": hint_sentence.format(
            current=anchor.current, arrow=ARROW, target=source.true_target
        ),
        "false_connection": hint_sentence.format(
            current=anchor.current, arrow=ARROW, target=source.false_target
        ),
    }


def branch_texts(source: Source, encoding: tiktoken.Encoding) -> dict[str, str]:
    """Length-matched branch texts for one source.

    The target is per source, not global: matching only has to hold *within* a
    source because every contrast is a within-source difference.
    """

    cores = branch_cores(source)
    active = {name: text for name, text in cores.items() if text}
    target = max(
        [MIN_INTERVENTION_TOKENS]
        + [token_length(encoding, text) for text in active.values()]
    )
    order = filler_order(source.source_id)
    texts = {"none": ""}
    for name, text in active.items():
        texts[name] = pad_to_tokens(text, target, encoding, order)

    lengths = [token_length(encoding, texts[name]) for name in active]
    spread = max(lengths) - min(lengths)
    if spread > INTERVENTION_TOKEN_TOLERANCE:
        raise ValueError(
            f"{source.source_id}: branch lengths span {spread} tokens "
            f"(tolerance {INTERVENTION_TOKEN_TOLERANCE})"
        )
    return texts


# ---------------------------------------------------------------------------
# Chat messages
# ---------------------------------------------------------------------------


def problem_messages(source: Source) -> list[dict[str, str]]:
    """The archived prompt, rebuilt by the project's own DSPy adapter.

    Reconstructing this by hand would silently change the system message and,
    for odd ``task_desc_id``, the graph serialization format, because
    ``GraphDescriber`` switches between adjacency and incident rendering on
    ``task_desc_id % 2``.
    """

    task = Task(
        trialID=source.trial_id,
        task_desc_id=TaskDescriptionID(str(source.task_id)),
        graph_naming=GraphNaming(source.naming),
        graph_description_order=GRAPH_ORDER,
    )
    return CoTStrategy().build_messages(task, OutputFormat.IDS)


def edited_trace(source: Source, branch_text: str) -> str:
    trace = f"{REASONING_HEADER}\n{source.prefix}"
    if branch_text:
        trace += f"\n\n{branch_text}"
    return trace


def build_messages(source: Source, branch_text: str) -> list[dict[str, str]]:
    return problem_messages(source) + [
        {"role": "assistant", "content": edited_trace(source, branch_text)},
        {"role": "user", "content": CONTINUATION_PROMPT},
    ]


def call_id(source_id: str, branch: str, replicate: int, model: str) -> str:
    payload = f"{source_id}|{branch}|{replicate}|{model}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class ManifestBuild:
    manifest: pd.DataFrame
    source_features: pd.DataFrame


def build_manifest(
    selected: pd.DataFrame,
    sources: dict[str, Source],
    encoding: tiktoken.Encoding,
    model: str,
    replicates: int,
) -> ManifestBuild:
    rows: list[dict] = []
    features: list[dict] = []
    for pair in selected.itertuples():
        for naming in ("random_naming", "names_naming"):
            source = sources[f"{pair.trial_id}|{pair.task_id}|{naming}"]
            features.append(
                {**source.feature_row(), "selection_cell": pair.selection_cell}
            )
            texts = branch_texts(source, encoding)
            base = problem_messages(source)
            for branch in BRANCHES:
                text = texts[branch]
                messages = base + [
                    {"role": "assistant", "content": edited_trace(source, text)},
                    {"role": "user", "content": CONTINUATION_PROMPT},
                ]
                prompt_tokens = sum(
                    token_length(encoding, message["content"]) for message in messages
                )
                for replicate in range(replicates):
                    rows.append(
                        {
                            "call_id": call_id(
                                source.source_id, branch, replicate, model
                            ),
                            "source_id": source.source_id,
                            "pair_id": f"{pair.trial_id}|{pair.task_id}",
                            "trial_id": source.trial_id,
                            "task_id": source.task_id,
                            "naming": naming,
                            "selection_cell": pair.selection_cell,
                            "serialization": pair.serialization,
                            "branch": branch,
                            "replicate": replicate,
                            "model": model,
                            "prefix_tokens": source.prefix_tokens,
                            "intervention_tokens": token_length(encoding, text),
                            "approx_prompt_tokens": prompt_tokens,
                            "anchor_path": json.dumps(list(source.anchor.path)),
                            "anchor_current": source.anchor.current,
                            "true_target": source.true_target,
                            "default_target": source.default_target,
                            "false_target": source.false_target,
                            "injected_candidate": json.dumps(
                                list(source.last_candidate.labels)
                            ),
                            "intervention_text": text,
                            "messages_json": json.dumps(messages, ensure_ascii=False),
                        }
                    )
    manifest = pd.DataFrame(rows)
    expected = len(selected) * 2 * len(BRANCHES) * replicates
    if len(manifest) != expected:
        raise RuntimeError(f"Manifest has {len(manifest)} rows, expected {expected}")
    if manifest.call_id.duplicated().any():
        raise RuntimeError("Duplicate call_id in manifest")
    return ManifestBuild(manifest=manifest, source_features=pd.DataFrame(features))
