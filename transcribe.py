"""Transcribe date-time-named WAV recordings with local OpenAI Whisper."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from retry_policy import is_retryable_transport_error
from segmentation import SegmentationConfig
from segmented_transcription import (
    DEFAULT_SEGMENTATION_CONFIG,
    LANGUAGE,
    AudioSource,
    SegmentedTranscript,
    json_default,
    transcribe_segmented,
)

FILENAME_PATTERN = re.compile(r"^\d{14}$")
WHISPER_STRATEGY = "whisper"
WHISPER_VERSION = "20250625"
MODEL_NAME = "small"
MODEL_SHA256 = "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"
CPU_THREADS = 4
SEGMENTATION_VERSION = 2
MERGE_VERSION = 2


class TranscriptionError(RuntimeError):
    """Raised when a recording cannot be transcribed or saved."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def find_recordings(root: Path) -> list[Path]:
    """Return valid date-time-named WAV files in chronological order."""
    recordings = []
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        stem = path.stem
        if not FILENAME_PATTERN.fullmatch(stem):
            continue
        try:
            recorded_at = datetime.strptime(stem, "%Y%m%d%H%M%S")
        except ValueError:
            continue
        recordings.append((recorded_at, path))
    return [path for _, path in sorted(recordings)]


def _write_segmented_diagnostics(
    recording: Path,
    result: SegmentedTranscript,
    diagnostics_root: Path | None,
) -> Path:
    root = diagnostics_root or recording.parent / ".scratch" / "long-audio-segmentation" / "local"
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = root / f"{recording.stem}-{timestamp}-whisper.windows.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for window in result.windows:
            output.write(json.dumps(window, ensure_ascii=False, default=json_default) + "\n")
    return path


def transcribe_recording(
    recording: Path,
    model: Any,
    *,
    strategy: str = WHISPER_STRATEGY,
    segmentation_config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
    diagnostics_root: Path | None = None,
) -> Path:
    """Transcribe one WAV and atomically save its complete same-name TXT."""
    if strategy != WHISPER_STRATEGY:
        raise ValueError(f"未知转写策略：{strategy}")
    transcript_path = recording.with_suffix(".txt")
    temporary_path = transcript_path.with_name(transcript_path.name + ".tmp")
    started_at = time.perf_counter()
    print(f"开始 [{strategy}] {recording.name}")
    try:
        def report_progress(stage: str, processed: float, total: float) -> None:
            if stage == "asr":
                print(f"{recording.name}: 已识别到 {processed:.1f}/{total:.1f} 秒")

        with AudioSource(recording) as source:
            segmented = transcribe_segmented(
                source,
                model,
                config=segmentation_config,
                on_progress=report_progress,
            )
        _write_segmented_diagnostics(recording, segmented, diagnostics_root)
        transcript = segmented.text
    except Exception as error:
        if isinstance(error, TranscriptionError):
            raise
        raise TranscriptionError(
            f"转写策略 {strategy} 处理 {recording.name} 失败：{error}",
            retryable=is_retryable_transport_error(error),
        ) from error

    if not transcript:
        raise TranscriptionError(f"转写策略 {strategy} 处理 {recording.name} 失败：模型返回了空转写结果")
    try:
        temporary_path.write_text(transcript + "\n", encoding="utf-8")
        temporary_path.replace(transcript_path)
    except OSError as error:
        temporary_path.unlink(missing_ok=True)
        raise TranscriptionError(f"转写 {recording.name} 失败：无法保存转写文本：{error}") from error

    elapsed = time.perf_counter() - started_at
    print(f"完成 [{strategy}] {recording.name} -> {transcript_path.name}（{elapsed:.1f} 秒）")
    return transcript_path


def transcribe_wavs(
    root: Path,
    model: Any,
    *,
    strategy: str = WHISPER_STRATEGY,
    segmentation_config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
    diagnostics_root: Path | None = None,
) -> list[Path]:
    """Transcribe each eligible WAV once and save its complete same-name TXT."""
    return [
        transcribe_recording(
            recording,
            model,
            strategy=strategy,
            segmentation_config=segmentation_config,
            diagnostics_root=diagnostics_root,
        )
        for recording in find_recordings(root)
    ]


def transcription_signature(
    strategy: str = WHISPER_STRATEGY,
    config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
) -> str:
    """Return the cache key for the exact output-producing transcription settings."""
    if strategy != WHISPER_STRATEGY:
        raise ValueError(f"未知转写策略：{strategy}")
    settings = {
        "asr": {
            "device": "cpu",
            "language": LANGUAGE,
            "model": MODEL_NAME,
            "model_sha256": MODEL_SHA256,
            "openai_whisper_version": WHISPER_VERSION,
            "threads": CPU_THREADS,
            "word_timestamps": True,
        },
        "merge_version": MERGE_VERSION,
        "segmentation": asdict(config),
        "segmentation_version": SEGMENTATION_VERSION,
        "strategy": WHISPER_STRATEGY,
        "temperature": 0,
    }
    encoded = json.dumps(settings, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return f"whisper-{MODEL_NAME}-v{WHISPER_VERSION}-{MODEL_SHA256}-{digest}"


TRANSCRIPTION_SIGNATURE = transcription_signature()


def load_local_model(strategy: str = WHISPER_STRATEGY) -> Any:
    """Load the pinned CPU model, downloading verified weights if needed."""
    if strategy != WHISPER_STRATEGY:
        raise ValueError(f"未知转写策略：{strategy}")
    try:
        import torch
        import whisper

        if getattr(whisper, "__version__", None) != WHISPER_VERSION:
            raise RuntimeError(f"需要 openai-whisper=={WHISPER_VERSION}。")
        torch.set_num_threads(CPU_THREADS)
        cache_root = os.environ.get("WHISPER_CACHE")
        return whisper.load_model(
            MODEL_NAME,
            device="cpu",
            download_root=cache_root or None,
        )
    except Exception as error:
        raise TranscriptionError(
            f"无法加载本机 Whisper 模型。请检查 openai-whisper=={WHISPER_VERSION}、"
            f"PyTorch CPU 依赖和网络连接；首次运行会下载约 500 MB 的模型权重。详情：{error}",
            retryable=is_retryable_transport_error(error),
        ) from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="使用本机 OpenAI Whisper 转写日期时间命名的 WAV 录音")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="WAV 文件所在目录（默认：项目根目录）",
    )
    parser.add_argument(
        "--strategy",
        choices=(WHISPER_STRATEGY,),
        default=WHISPER_STRATEGY,
        help="转写策略（当前仅支持 whisper）",
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f"目录不存在：{args.root}")
    recordings = find_recordings(args.root)
    if not recordings:
        print(f"{args.root} 中没有符合日期时间命名规则的 WAV 文件。")
        return 0
    print(f"找到 {len(recordings)} 份录音。正在加载本机 Whisper 模型…")
    try:
        model = load_local_model(args.strategy)
        outputs = transcribe_wavs(args.root, model, strategy=args.strategy)
    except TranscriptionError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"完成 {len(outputs)} 份录音转写。原始 WAV 保持不变。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
