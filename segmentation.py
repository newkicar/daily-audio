"""Fixed-window segmentation and conservative overlap merging for Whisper."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class SegmentationConfig:
    window_seconds: float = 300.0
    overlap_seconds: float = 10.0


@dataclass(frozen=True)
class Window:
    core_start_sample: int
    core_end_sample: int
    input_start_sample: int
    input_end_sample: int
    cut_reason: str


@dataclass(frozen=True)
class AlignedToken:
    text: str
    start_ms: float
    end_ms: float
    char_start: int
    char_end: int


@dataclass(frozen=True)
class TranscriptChunk:
    text: str
    tokens: tuple[AlignedToken, ...] | None
    input_start_sample: int
    input_end_sample: int
    cut_reason: str
    alignment_error: str | None = None


@dataclass(frozen=True)
class MergeDecision:
    matched_tokens: int
    reason: str
    review_required: bool = False
    shared_start_seconds: float | None = None
    shared_end_seconds: float | None = None


def build_fixed_windows(
    total_samples: int,
    config: SegmentationConfig = SegmentationConfig(),
    sample_rate: int = SAMPLE_RATE,
) -> list[Window]:
    """Cover an audio timeline with bounded windows and a shared overlap."""
    if total_samples < 0 or sample_rate <= 0:
        raise ValueError("sample count and sample rate must be non-negative and positive")
    window_size = round(config.window_seconds * sample_rate)
    overlap = round(config.overlap_seconds * sample_rate)
    if window_size <= 0 or not 0 < overlap < window_size:
        raise ValueError("overlap must be positive and shorter than each input window")

    windows = []
    start = 0
    while start < total_samples:
        end = min(total_samples, start + window_size)
        half_overlap = overlap // 2
        windows.append(
            Window(
                core_start_sample=0 if not windows else start + half_overlap,
                core_end_sample=total_samples if end == total_samples else end - half_overlap,
                input_start_sample=start,
                input_end_sample=end,
                cut_reason="file_end" if end == total_samples else "forced_limit",
            )
        )
        if end == total_samples:
            break
        start = end - overlap
    return windows


def normalize_text(text: str) -> str:
    """Keep only normalized letters and numbers for conservative token matching."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in normalized if unicodedata.category(char)[0] in "LN")


def _token_match(
    left: Sequence[AlignedToken],
    right: Sequence[AlignedToken],
    shared_start_ms: float,
    shared_end_ms: float,
) -> tuple[int, str]:
    limit = min(len(left), len(right))
    text_match = False
    for count in range(limit, 0, -1):
        left_tokens = left[-count:]
        right_tokens = right[:count]
        norms = [normalize_text(token.text) for token in right_tokens]
        if not all(norms):
            continue
        if [normalize_text(token.text) for token in left_tokens] != norms:
            continue
        text_match = True
        if not all(
            max(token.start_ms, shared_start_ms) < min(token.end_ms, shared_end_ms)
            for token in (*left_tokens, *right_tokens)
        ):
            continue
        if all(
            max(a.start_ms, b.start_ms) < min(a.end_ms, b.end_ms)
            for a, b in zip(left_tokens, right_tokens, strict=True)
        ):
            return count, "aligned_duplicate"
    return 0, "timestamp_mismatch" if text_match else "text_mismatch"


def _tokens_are_trusted(
    tokens: Sequence[AlignedToken],
    text: str,
    input_start_ms: float,
    input_end_ms: float,
) -> bool:
    if not tokens or not normalize_text(text):
        return False
    if "".join(normalize_text(token.text) for token in tokens) != normalize_text(text):
        return False

    previous_start = float("-inf")
    previous_end = float("-inf")
    previous_char_end = 0
    for token in tokens:
        if (
            not math.isfinite(token.start_ms)
            or not math.isfinite(token.end_ms)
            or token.start_ms < input_start_ms
            or token.end_ms > input_end_ms
            or token.start_ms >= token.end_ms
            or token.start_ms < previous_start
            or token.end_ms < previous_end
            or token.char_start < previous_char_end
            or token.char_end <= token.char_start
            or token.char_end > len(text)
            or normalize_text(text[token.char_start : token.char_end])
            != normalize_text(token.text)
        ):
            return False
        previous_start = token.start_ms
        previous_end = token.end_ms
        previous_char_end = token.char_end
    return True


def _leading_punctuation_end(text: str, offset: int) -> int:
    while offset < len(text):
        char = text[offset]
        if not char.isspace() and unicodedata.category(char)[0] != "P":
            break
        offset += 1
    return offset


def _join_text(left: str, right: str) -> str:
    if not left or not right or left[-1].isspace() or right[0].isspace():
        return left + right
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return f"{left} {right}"
    return left + right


def merge_chunks(
    chunks: Sequence[TranscriptChunk],
    sample_rate: int = SAMPLE_RATE,
) -> tuple[str, list[MergeDecision]]:
    """Deduplicate only aligned text events inside a shared audio range."""
    merged = ""
    decisions = []
    previous: TranscriptChunk | None = None
    for chunk in chunks:
        remaining = chunk.text
        matched = 0
        reason = "first_window" if previous is None else "no_overlap_match"
        review_required = False
        shared_start_seconds = None
        shared_end_seconds = None
        if previous is not None:
            shared_start = max(previous.input_start_sample, chunk.input_start_sample)
            shared_end = min(previous.input_end_sample, chunk.input_end_sample)
            if shared_end > shared_start:
                shared_start_seconds = shared_start / sample_rate
                shared_end_seconds = shared_end / sample_rate
                shared_start_ms = shared_start * 1000 / sample_rate
                shared_end_ms = shared_end * 1000 / sample_rate
                if previous.tokens is None or chunk.tokens is None:
                    reason = chunk.alignment_error or previous.alignment_error or "missing_timestamps"
                    review_required = True
                else:
                    previous_start_ms = previous.input_start_sample * 1000 / sample_rate
                    previous_end_ms = previous.input_end_sample * 1000 / sample_rate
                    chunk_start_ms = chunk.input_start_sample * 1000 / sample_rate
                    chunk_end_ms = chunk.input_end_sample * 1000 / sample_rate
                    if not _tokens_are_trusted(
                        previous.tokens, previous.text, previous_start_ms, previous_end_ms
                    ) or not _tokens_are_trusted(
                        chunk.tokens, chunk.text, chunk_start_ms, chunk_end_ms
                    ):
                        reason = "untrusted_timestamps"
                        review_required = True
                    else:
                        matched, reason = _token_match(
                            previous.tokens, chunk.tokens, shared_start_ms, shared_end_ms
                        )
                    if matched:
                        boundary = chunk.tokens[matched - 1].char_end
                        remaining = chunk.text[boundary:]
                        if (
                            previous.text.rstrip()
                            and unicodedata.category(previous.text.rstrip()[-1])[0] == "P"
                        ):
                            boundary = _leading_punctuation_end(chunk.text, boundary)
                            remaining = chunk.text[boundary:]
                        reason = "aligned_duplicate"
                    else:
                        review_required = True
            else:
                reason = "no_shared_audio"
        if remaining:
            merged = _join_text(merged, remaining)
        decisions.append(
            MergeDecision(
                matched,
                reason,
                review_required,
                shared_start_seconds,
                shared_end_seconds,
            )
        )
        previous = chunk
    return merged.strip(), decisions
