"""Map candidate tokens back to graph labels.

A top-k entry is a vote for a label if it could *begin* that label. Multi-token
labels make this many-to-many: if ``Elijah`` and ``Elizabeth`` both start with
the token ``Eli``, then seeing ``Eli`` in the top-k is a vote for both, and the
model has not yet chosen between them.

That ambiguity is not noise to be smoothed away — it is a mechanism-level form
of confusability that operates *inside* the tokenizer, needs no embedding model
to measure, and differs systematically between conditions. Digit labels almost
never collide at the first token; human names frequently do. If the names
penalty has a representational cause, this is one of the few places it could
act that is directly observable. ``collision_report`` quantifies it per label
set so it can be tested rather than assumed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

LAST_TOKENIZER_ERROR = ""


def normalise(token: str) -> str:
    """Strip the leading-space marker that most BPE variants carry."""

    return token.lstrip(" \t\n\u0120\u2581")


@dataclass(frozen=True)
class LabelResolver:
    """Resolves candidate tokens to the labels they could begin.

    Two modes, and the difference between them is not cosmetic.

    ``exact`` (correct): a candidate token votes for label *L* only if it **is
    the actual first token of L** under the model's own encoding. This requires
    tiktoken.

    ``prefix`` (fallback, wrong for numerals): a candidate votes for every label
    it is a string prefix of. Under o200k_base, digit runs of up to three
    characters are single tokens, so ``" 10"`` is emitted whole and a model
    producing ``" 1"`` has *fully committed* to node 1. The prefix rule
    nevertheless splits that mass across ``{1, 10, 11, ..., 19}``, which
    deflates ``adjacency_mass``, inflates ``node_entropy`` and inflates
    ``emitted_rank`` — but only in the Numeric condition, because human names
    have no proper-prefix relations. That is a one-sided artifact large enough
    to invert the primary comparison, so the fallback exists only to keep the
    pipeline runnable and must never carry a result.
    """

    labels: tuple[str, ...]
    _by_token: Mapping[str, frozenset[str]]
    mode: str = "prefix"

    @classmethod
    def build(
        cls,
        labels: Iterable[str],
        first_tokens: Mapping[str, str] | None = None,
    ) -> "LabelResolver":
        labels = tuple(sorted(set(labels)))
        table: dict[str, set[str]] = defaultdict(set)

        if first_tokens is not None:
            for label in labels:
                token = first_tokens.get(label)
                if token is None:
                    raise ValueError(f"no first token supplied for label {label!r}")
                table[normalise(token).casefold()].add(label)
            return cls(
                labels=labels,
                _by_token={k: frozenset(v) for k, v in table.items()},
                mode="exact",
            )

        for label in labels:
            for cut in range(1, len(label) + 1):
                table[label[:cut].casefold()].add(label)
        return cls(
            labels=labels,
            _by_token={k: frozenset(v) for k, v in table.items()},
            mode="prefix",
        )

    def resolve(self, token: str) -> frozenset[str]:
        """Labels this token could begin. Empty if it is not a label token."""

        key = normalise(token).casefold()
        if not key:
            return frozenset()
        return self._by_token.get(key, frozenset())

    def is_label_token(self, token: str) -> bool:
        return bool(self.resolve(token))


def collision_report(labels: Sequence[str]) -> dict[str, float]:
    """How much first-token ambiguity does this label set carry?

    Two different things are reported, because they disagree and the
    disagreement matters.

    ``proper_prefix_fraction`` is exact and tokenizer-free: the share of labels
    that are a proper prefix of another label. Emitting such a label leaves the
    model genuinely uncommitted — after ``" 1"`` it may still be heading for
    ``13``. This is the measure that matters, and it is the one a naive
    fixed-length analysis gets wrong: digit labels look collision-free at
    prefix length 2 while in fact every single digit is a live prefix of ten
    two-digit nodes.

    ``prefix{k}_ambiguous_fraction`` is the fixed-length version, kept for
    comparison across possible tokenizer splits. Read it alongside the exact
    measure, never instead of it.
    """

    labels = sorted(set(labels))
    out: dict[str, float] = {"n_labels": float(len(labels))}

    prefix_of_other = [
        label
        for label in labels
        if any(other != label and other.startswith(label) for other in labels)
    ]
    out["proper_prefix_fraction"] = (
        len(prefix_of_other) / len(labels) if labels else float("nan")
    )
    out["max_labels_sharing_a_prefix"] = float(
        max(
            (sum(1 for other in labels if other.startswith(label)) for label in labels),
            default=0,
        )
    )

    for cut in (1, 2, 3, 4):
        groups: dict[str, set[str]] = defaultdict(set)
        for label in labels:
            groups[label[:cut].casefold()].add(label)
        sizes = [len(group) for group in groups.values()]
        ambiguous = sum(size for size in sizes if size > 1)
        out[f"prefix{cut}_distinct"] = float(len(groups))
        out[f"prefix{cut}_ambiguous_fraction"] = (
            ambiguous / len(labels) if labels else float("nan")
        )
        out[f"prefix{cut}_max_group"] = float(max(sizes)) if sizes else float("nan")
    return out


def tiktoken_first_tokens(
    labels: Sequence[str], encoding_name: str = "o200k_base"
) -> dict[str, str] | None:
    """True first token per label, or ``None`` with the reason in
    :data:`LAST_TOKENIZER_ERROR`.

    Fails soft rather than raising, because the encoding can be unavailable for
    two quite different reasons — tiktoken not installed, or installed but
    unable to fetch its BPE file on a cold cache with no network — and the
    caller needs to keep running and warn rather than crash. The caller is
    responsible for making that warning loud: the prefix fallback is not a
    valid basis for a result.
    """

    global LAST_TOKENIZER_ERROR
    try:
        import tiktoken
    except ImportError:
        LAST_TOKENIZER_ERROR = "tiktoken is not installed (pip install tiktoken)"
        return None
    try:
        encoding = tiktoken.get_encoding(encoding_name)
    except Exception as exc:  # network, cache, or unknown encoding name
        LAST_TOKENIZER_ERROR = (
            f"tiktoken could not load {encoding_name!r} ({type(exc).__name__}). "
            "It downloads its BPE file on first use; run once with network "
            "access, or set TIKTOKEN_CACHE_DIR to a populated cache."
        )
        return None

    out: dict[str, str] = {}
    problems: list[str] = []
    for label in labels:
        # Labels appear mid-sentence, so encode the leading-space form. But the
        # space is NOT always merged into the following token: o200k keeps it
        # separate before digit runs, so " 13" encodes as [" ", "13"]. Taking
        # pieces[:1] blindly then yields a bare space, whose normalised key is
        # empty, and every numeric label silently resolves to nothing. Walk
        # forward to the first token that actually introduces label text.
        pieces = encoding.encode(" " + label)
        chosen = ""
        for i in range(1, len(pieces) + 1):
            if encoding.decode(pieces[:i]).strip():
                chosen = encoding.decode(pieces[i - 1 : i])
                break
        key = chosen.strip().casefold()
        if not key or not label.casefold().startswith(key):
            problems.append(label)
        out[label] = chosen

    if problems:
        LAST_TOKENIZER_ERROR = (
            f"first-token extraction failed for {len(problems)} label(s), "
            f"e.g. {problems[:5]}. Refusing to build a resolver that would "
            "match nothing."
        )
        return None

    LAST_TOKENIZER_ERROR = ""
    return out
