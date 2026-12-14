"""Align returned tokens to text, and find where node labels were emitted.

Alignment uses the token strings the API returns rather than re-tokenising with
tiktoken. Concatenating them reproduces the completion exactly, so a cumulative
byte offset gives an exact token-to-character map with no tokeniser-version
risk. Offsets are tracked in **bytes** because a multi-byte character split
across two tokens would otherwise desynchronise the map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, Sequence

ARROW = re.compile(r"\s*(?:->|-->|→|=>)\s*")


@dataclass(frozen=True)
class TokenSpan:
    index: int
    token: str
    start: int  # byte offset, inclusive
    end: int  # byte offset, exclusive


@dataclass(frozen=True)
class LabelHit:
    """One place in the completion where a graph label was emitted."""

    label: str
    char_start: int
    char_end: int
    first_token_index: int
    token_indices: tuple[int, ...]
    in_route: bool = False
    prev_label: str | None = None
    step_position: int | None = None  # index within its arrow chain


def token_spans(tokens: Sequence[str]) -> tuple[list[TokenSpan], str]:
    """Byte-offset span per token, plus the reconstructed completion."""

    spans: list[TokenSpan] = []
    cursor = 0
    for i, token in enumerate(tokens):
        width = len(token.encode("utf-8"))
        spans.append(TokenSpan(index=i, token=token, start=cursor, end=cursor + width))
        cursor += width
    return spans, "".join(tokens)


def _byte_to_token(spans: Sequence[TokenSpan]) -> dict[int, int]:
    """Map every byte offset to the token covering it."""

    lookup: dict[int, int] = {}
    for span in spans:
        for offset in range(span.start, span.end):
            lookup[offset] = span.index
    return lookup


def label_pattern(labels: Iterable[str]) -> re.Pattern:
    """Match any label as a whole word, longest first.

    Longest-first matters: with a pool containing both ``2`` and ``23``, a
    shorter alternative listed first would match the leading digit of the
    longer one and silently mis-locate every two-digit node.
    """

    ordered = sorted(set(labels), key=len, reverse=True)
    if not ordered:
        raise ValueError("no labels supplied")
    body = "|".join(re.escape(label) for label in ordered)
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])")


def find_label_hits(
    tokens: Sequence[str], labels: Iterable[str]
) -> tuple[list[LabelHit], str]:
    """Every emission of a graph label, tagged with route context."""

    spans, text = token_spans(tokens)
    lookup = _byte_to_token(spans)
    pattern = label_pattern(labels)

    raw: list[tuple[str, int, int, int, tuple[int, ...]]] = []
    for match in pattern.finditer(text):
        start_byte = len(text[: match.start()].encode("utf-8"))
        end_byte = len(text[: match.end()].encode("utf-8"))
        covered = sorted(
            {lookup[b] for b in range(start_byte, end_byte) if b in lookup}
        )
        if not covered:
            continue
        raw.append((match.group(0), match.start(), match.end(), covered[0], tuple(covered)))

    hits = [
        LabelHit(
            label=label,
            char_start=cs,
            char_end=ce,
            first_token_index=first,
            token_indices=covered,
        )
        for label, cs, ce, first, covered in raw
    ]
    return _tag_routes(hits, text), text


def _tag_routes(hits: Sequence[LabelHit], text: str) -> list[LabelHit]:
    """Mark labels that continue an arrow chain, and record the previous node.

    A label is a *route step* when the text between it and the preceding label
    is nothing but an arrow. Those are the positions where the graph defines a
    correct answer, so they are the only ones where adjacency can be scored.
    """

    tagged: list[LabelHit] = []
    chain = 0
    for i, hit in enumerate(hits):
        prev_label = None
        in_route = False
        if i > 0:
            gap = text[hits[i - 1].char_end : hit.char_start]
            if ARROW.fullmatch(gap):
                in_route = True
                prev_label = hits[i - 1].label
                chain += 1
            else:
                chain = 0
        else:
            chain = 0
        tagged.append(
            LabelHit(
                label=hit.label,
                char_start=hit.char_start,
                char_end=hit.char_end,
                first_token_index=hit.first_token_index,
                token_indices=hit.token_indices,
                in_route=in_route,
                prev_label=prev_label,
                step_position=chain if in_route else None,
            )
        )
    return tagged


def extract_tokens(logprob_content: Sequence[dict]) -> list[str]:
    """Pull the token strings out of an OpenAI ``logprobs.content`` array."""

    return [entry["token"] for entry in logprob_content]
