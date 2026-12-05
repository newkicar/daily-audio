"""Bounded audio reads and long-file transcription with OpenAI Whisper."""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
import unicodedata
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from segmentation import (
    SAMPLE_RATE,
    AlignedToken,
    SegmentationConfig,
    TranscriptChunk,
    build_fixed_windows,
    merge_chunks,
)

LANGUAGE = "zh"
DEFAULT_SEGMENTATION_CONFIG = SegmentationConfig()


class SegmentedTranscriptionError(RuntimeError):
    """Raised when audio input or chunk transcription cannot complete."""


class AudioSourceError(SegmentedTranscriptionError):
    """Raised when a recording cannot be decoded or read."""


class AudioSource:
    """Randomly read 16 kHz mono PCM16 samples with bounded memory."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._wave: wave.Wave_read | None = None
        self._decoded: Any = None
        self.last_read_samples = 0
        self.last_read_at: float | None = None
        self.source_format = "ffmpeg-normalized-pcm16"
        try:
            wav_file = wave.open(str(path), "rb")  # noqa: SIM115 -- owned until AudioSource.close().
        except (wave.Error, EOFError, OSError):
            wav_file = None
        if wav_file is not None:
            params = wav_file.getparams()
            if (
                params.nchannels == 1
                and params.sampwidth == 2
                and params.framerate == SAMPLE_RATE
                and params.comptype == "NONE"
            ):
                self._wave = wav_file
                self.total_samples = params.nframes
                self.source_format = "wav-pcm16-mono-16000hz"
                return
            wav_file.close()
        self._decode_with_ffmpeg()

    def _decode_with_ffmpeg(self) -> None:
        self._decoded = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 -- owned until close().
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(self.path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ]
        with tempfile.TemporaryFile(mode="w+b") as errors:
            try:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
            except FileNotFoundError as error:
                self._decoded.close()
                raise AudioSourceError("非标准 WAV 需要 PATH 中可用的 FFmpeg。") from error
            try:
                assert process.stdout is not None
                with process.stdout:
                    while block := process.stdout.read(1024 * 1024):
                        self._decoded.write(block)
                return_code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                self._decoded.close()
                raise
            if return_code:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                self._decoded.close()
                raise AudioSourceError(f"FFmpeg 解码失败（退出码 {return_code}）：{detail}")
        byte_count = self._decoded.tell()
        if byte_count % 2:
            self._decoded.close()
            raise AudioSourceError("FFmpeg 返回了不完整的 PCM16 样本。")
        self.total_samples = byte_count // 2
        self._decoded.seek(0)

    def read(self, start_sample: int, end_sample: int) -> np.ndarray:
        if start_sample < 0 or end_sample < start_sample or end_sample > self.total_samples:
            raise ValueError("audio sample range is outside the source")
        byte_count = (end_sample - start_sample) * 2
        if self._wave is not None:
            self._wave.setpos(start_sample)
            data = self._wave.readframes(end_sample - start_sample)
        else:
            self._decoded.seek(start_sample * 2)
            data = self._decoded.read(byte_count)
        if len(data) != byte_count:
            raise AudioSourceError("WAV/FFmpeg 音频读取提前结束。")
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        self.last_read_samples = len(audio)
        self.last_read_at = time.perf_counter()
        return audio

    def close(self) -> None:
        if self._wave is not None:
            self._wave.close()
        if self._decoded is not None:
            self._decoded.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(frozen=True)
class SegmentedTranscript:
    text: str
    windows: tuple[dict[str, Any], ...]
    metrics: dict[str, Any]


def postprocess_text(result: dict[str, Any]) -> str:
    text = result.get("text")
    return text.strip() if isinstance(text, str) else ""


def _normalized_char_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    normalized = []
    spans = []
    for index, char in enumerate(text):
        for item in unicodedata.normalize("NFKC", char).casefold():
            if unicodedata.category(item)[0] in "LN":
                normalized.append(item)
                spans.append((index, index + 1))
    return "".join(normalized), spans


def _word_items(result: dict[str, Any]) -> list[dict[str, Any]]:
    segments = result.get("segments")
    if not isinstance(segments, (list, tuple)):
        return []
    return [
        word
        for segment in segments
        if isinstance(segment, dict) and isinstance(segment.get("words"), (list, tuple))
        for word in segment["words"]
        if isinstance(word, dict)
    ]


def aligned_tokens(
    result: dict[str, Any],
    window_start_sample: int,
    surface_text: str | None = None,
) -> tuple[AlignedToken, ...] | None:
    """Map Whisper word timestamps back to the displayed text."""
    text = result.get("text")
    words = _word_items(result)
    if not isinstance(text, str) or not words:
        return None
    normalized_text, spans = _normalized_char_spans(surface_text if surface_text is not None else text)
    word_texts = [word.get("word", "") for word in words]
    if not all(isinstance(word, str) for word in word_texts):
        return None
    normalized_words = [_normalized_char_spans(word)[0] for word in word_texts]
    if "".join(normalized_words) != normalized_text or not normalized_text:
        return None

    tokens = []
    character_offset = 0
    base_ms = window_start_sample * 1000 / SAMPLE_RATE
    for word, word_text in zip(words, word_texts, strict=True):
        normalized_word = _normalized_char_spans(word_text)[0]
        try:
            start = float(word["start"])
            end = float(word["end"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            not normalized_word
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            return None
        char_start = character_offset
        char_end = char_start + len(normalized_word)
        tokens.append(
            AlignedToken(
                word_text,
                base_ms + start * 1000,
                base_ms + end * 1000,
                spans[char_start][0],
                spans[char_end - 1][1],
            )
        )
        character_offset = char_end
    return tuple(tokens)


def _alignment_error(result: dict[str, Any], surface_text: str) -> str:
    words = _word_items(result)
    if not words:
        return "missing_timestamps"
    word_texts = [word.get("word", "") for word in words]
    if not all(isinstance(word, str) for word in word_texts):
        return "untrusted_timestamps"
    normalized_words = "".join(_normalized_char_spans(word)[0] for word in word_texts)
    if normalized_words != _normalized_char_spans(surface_text)[0]:
        return "text_mismatch"
    return "untrusted_timestamps"


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def transcribe_segmented(
    source: AudioSource,
    asr_model: Any,
    start_sample: int = 0,
    end_sample: int | None = None,
    config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
    on_progress: Callable[[str, float, float], None] | None = None,
) -> SegmentedTranscript:
    """Transcribe bounded overlapping windows and merge only timestamp-aligned duplicates."""
    actual_end = source.total_samples if end_sample is None else end_sample
    if start_sample < 0 or actual_end <= start_sample or actual_end > source.total_samples:
        raise ValueError("selected audio range is outside the recording")

    total_samples = actual_end - start_sample
    windows = build_fixed_windows(total_samples, config)
    chunks = []
    records = []
    inference_total = 0.0
    for index, window in enumerate(windows):
        absolute_start = start_sample + window.input_start_sample
        absolute_end = start_sample + window.input_end_sample
        audio = source.read(absolute_start, absolute_end)
        call_started = time.perf_counter()
        result = asr_model.transcribe(
            audio,
            language=LANGUAGE,
            fp16=False,
            temperature=0,
            word_timestamps=True,
            verbose=False,
        )
        inference_seconds = time.perf_counter() - call_started
        inference_total += inference_seconds
        text = postprocess_text(result)
        tokens = aligned_tokens(result, absolute_start, text)
        boundary_reason = "first_window" if index == 0 else "forced_limit"
        chunks.append(
            TranscriptChunk(
                text,
                tokens,
                absolute_start,
                absolute_end,
                boundary_reason,
                None if tokens is not None else _alignment_error(result, text),
            )
        )
        records.append(
            {
                "index": index,
                "source_input_start_seconds": round(absolute_start / SAMPLE_RATE, 3),
                "source_input_end_seconds": round(absolute_end / SAMPLE_RATE, 3),
                "inference_seconds": round(inference_seconds, 3),
                "character_count": len(text),
                "word_count": len(_word_items(result)),
                "timestamps_aligned": tokens is not None,
                "alignment_error": None if tokens is not None else _alignment_error(result, text),
            }
        )
        if on_progress is not None:
            on_progress("asr", window.core_end_sample / SAMPLE_RATE, total_samples / SAMPLE_RATE)

    text, decisions = merge_chunks(chunks)
    for record, decision in zip(records, decisions, strict=True):
        record["merge_decision"] = asdict(decision)
    if not text.strip():
        raise SegmentedTranscriptionError("Whisper 未返回可用文本。")

    durations = [
        (window.input_end_sample - window.input_start_sample) / SAMPLE_RATE
        for window in windows
    ]
    return SegmentedTranscript(
        text,
        tuple(records),
        {
            "window_count": len(windows),
            "window_lengths_seconds": durations,
            "overlap_seconds": config.overlap_seconds,
            "asr_seconds": round(inference_total, 3),
            "max_audio_buffer_seconds": max(durations, default=0),
            "parameters": asdict(config),
        },
    )
