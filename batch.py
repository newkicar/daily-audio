"""Run a resumable daily transcription and summary batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from segmentation import SegmentationConfig
from summarize import default_data_root, run_daily_summary
from transcribe import (
    DEFAULT_SEGMENTATION_CONFIG,
    TRANSCRIPTION_SIGNATURE,
    WHISPER_STRATEGY,
    find_recordings,
    load_local_model,
    transcribe_recording,
    transcription_signature,
)

PROGRESS_FILENAME = ".daily-audio-progress.json"
Transcriber = Callable[[Path], Path]
Summarizer = Callable[[str, Path], Path]
Result = TypeVar("Result")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int
    delay: float


class DailyBatchError(RuntimeError):
    """Raised when a daily batch cannot be completed safely."""


def _day_key(value: str | None) -> str | None:
    if value is None:
        return None
    digits = value.replace("-", "")
    if len(digits) != 8 or not digits.isdigit():
        raise DailyBatchError("日期格式应为 YYYYMMDD 或 YYYY-MM-DD。")
    try:
        return datetime.strptime(digits, "%Y%m%d").strftime("%Y%m%d")
    except ValueError as error:
        raise DailyBatchError(f"日期无效：{value}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _recordings_by_day(root: Path, selected_day: str | None) -> dict[str, list[Path]]:
    recordings_by_day: dict[str, list[Path]] = {}
    for recording in find_recordings(root):
        recording_day = recording.stem[:8]
        if selected_day is None or recording_day == selected_day:
            recordings_by_day.setdefault(recording_day, []).append(recording)
    return recordings_by_day


def _batch_data_root(root: Path | None) -> Path:
    if root is not None:
        project_root = Path(root)
        if not project_root.is_dir():
            raise DailyBatchError(f"数据目录不存在：{project_root}")
        return project_root
    project_root = default_data_root()
    try:
        project_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise DailyBatchError("无法创建默认数据目录 DailyAudio；请检查用户目录权限。") from error
    return project_root


@dataclass
class BatchProgress:
    path: Path
    recordings: dict[str, dict[str, str]]
    signature: str = TRANSCRIPTION_SIGNATURE

    @classmethod
    def load(cls, path: Path, signature: str = TRANSCRIPTION_SIGNATURE) -> BatchProgress:
        if not path.exists():
            return cls(path, {}, signature)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise DailyBatchError(f"无法读取批次进度 {path.name}：{error}") from error
        recordings = value.get("recordings") if isinstance(value, dict) else None
        if not isinstance(recordings, dict) or value.get("version") != 1:
            raise DailyBatchError(f"批次进度 {path.name} 格式无效，请保留转写 TXT 并检查此文件。")
        return cls(path, recordings, signature)

    def is_cached(self, recording: Path, source_digest: str) -> bool:
        transcript_path = recording.with_suffix(".txt")
        entry = self.recordings.get(recording.name)
        if not isinstance(entry, dict) or not transcript_path.is_file():
            return False
        if entry.get("transcription_signature") != self.signature:
            # Signatureless legacy records cannot prove which VAD limit produced the TXT.
            return False
        if entry.get("source_sha256") != source_digest:
            return False
        try:
            return entry.get("transcript_sha256") == _sha256(transcript_path)
        except OSError:
            return False

    def save_transcript(self, recording: Path, source_digest: str, transcript_digest: str) -> None:
        self.recordings[recording.name] = {
            "source_sha256": source_digest,
            "transcript_sha256": transcript_digest,
            "transcription_signature": self.signature,
        }
        temporary_path = self.path.with_name(self.path.name + ".tmp")
        content = json.dumps({"version": 1, "recordings": self.recordings}, ensure_ascii=False, indent=2) + "\n"
        try:
            temporary_path.write_text(content, encoding="utf-8")
            temporary_path.replace(self.path)
        except OSError as error:
            temporary_path.unlink(missing_ok=True)
            raise DailyBatchError(f"无法保存批次进度 {self.path.name}：{error}") from error


def _retry_wait(policy: RetryPolicy, attempt: int, action: str, error: Exception) -> None:
    delay = policy.delay * 2 ** (attempt - 1)
    print(
        f"{action}暂时失败（第 {attempt}/{policy.max_attempts} 次），"
        f"{delay:.1f} 秒后重试：{error}",
        file=sys.stderr,
    )
    if delay:
        time.sleep(delay)


def _run_with_retries(
    action: str,
    operation: Callable[[], Result],
    retry: RetryPolicy,
    recovery: str,
) -> Result:
    for attempt in range(1, retry.max_attempts + 1):
        try:
            return operation()
        except Exception as error:
            if not getattr(error, "retryable", False) or attempt == retry.max_attempts:
                raise DailyBatchError(f"{action}在 {attempt} 次尝试后仍失败：{error}。{recovery}") from error
            _retry_wait(retry, attempt, action, error)
    raise AssertionError("重试循环应返回或抛出异常")


def _transcribe_with_retries(
    recording: Path,
    transcriber: Transcriber,
    progress: BatchProgress,
    source_digest: str,
    retry: RetryPolicy,
) -> Path:
    transcript_path = recording.with_suffix(".txt")

    def transcribe_and_hash() -> str:
        written_path = Path(transcriber(recording))
        if written_path.resolve() != transcript_path.resolve() or not transcript_path.is_file():
            raise DailyBatchError(f"转写器未生成预期文件 {transcript_path.name}。")
        return _sha256(transcript_path)

    transcript_digest = _run_with_retries(
        f"转写 {recording.name}",
        transcribe_and_hash,
        retry,
        "其它成功转写已保留，修复后重新运行即可继续。",
    )
    progress.save_transcript(recording, source_digest, transcript_digest)
    return transcript_path


def _summarize_with_retries(
    day: str,
    root: Path,
    summarizer: Summarizer,
    retry: RetryPolicy,
) -> Path:
    def summarize() -> Path:
        report_path = Path(summarizer(day, root))
        if not report_path.is_file():
            raise DailyBatchError(f"总结器未生成预期日报文件：{report_path}")
        return report_path

    return _run_with_retries(
        f"生成 {day} 日报",
        summarize,
        retry,
        "所有成功转写已保留，重新运行将从日报步骤继续。",
    )


def _process_day(
    day: str,
    recordings: list[Path],
    root: Path,
    transcriber: Transcriber,
    summarizer: Summarizer,
    progress: BatchProgress,
    retry: RetryPolicy,
    daily_summary: bool,
) -> Path | None:
    for recording in recordings:
        try:
            source_digest = _sha256(recording)
        except OSError as error:
            raise DailyBatchError(f"无法读取录音 {recording.name}：{error}") from error
        transcript_path = recording.with_suffix(".txt")
        if progress.is_cached(recording, source_digest):
            print(f"复用已完成转写：{transcript_path.name}")
            continue
        _transcribe_with_retries(recording, transcriber, progress, source_digest, retry)
    if daily_summary:
        return _summarize_with_retries(day, root, summarizer, retry)
    return None


def run_daily_batch(
    root: Path | None = None,
    *,
    day: str | None = None,
    strategy: str = WHISPER_STRATEGY,
    segmentation_config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
    transcriber: Transcriber | None = None,
    summarizer: Summarizer = run_daily_summary,
    daily_summary: bool = False,
    max_attempts: int = 3,
    retry_delay: float = 1.0,
) -> list[Path]:
    """Transcribe selected recordings and optionally request one selected day's report."""
    if max_attempts < 1 or retry_delay < 0:
        raise ValueError("max_attempts 必须至少为 1，retry_delay 不能小于 0。")
    selected_day = _day_key(day)
    if daily_summary and selected_day is None:
        raise DailyBatchError("生成云端日报时必须通过 --date 指定单个日期。")
    project_root = _batch_data_root(root)
    signature = transcription_signature(strategy, segmentation_config)
    recordings_by_day = _recordings_by_day(project_root, selected_day)
    if not recordings_by_day:
        print("没有找到符合条件的 WAV 录音。")
        return []

    progress = BatchProgress.load(project_root / PROGRESS_FILENAME, signature)
    loaded_model = None

    def default_transcriber(recording: Path) -> Path:
        nonlocal loaded_model
        if loaded_model is None:
            loaded_model = load_local_model(strategy)
        return transcribe_recording(
            recording,
            loaded_model,
            strategy=strategy,
            segmentation_config=segmentation_config,
            diagnostics_root=project_root / ".scratch" / "long-audio-segmentation" / "local",
        )

    active_transcriber = transcriber or default_transcriber
    retry = RetryPolicy(max_attempts, retry_delay)
    reports = []
    for recording_day, recordings in sorted(recordings_by_day.items()):
        report = _process_day(
            recording_day,
            recordings,
            project_root,
            active_transcriber,
            summarizer,
            progress,
            retry,
            daily_summary,
        )
        if report is not None:
            reports.append(report)
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按日转写 WAV 录音；云端日报需显式开启")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="数据目录（默认 ~/DailyAudio）",
    )
    parser.add_argument("--date", help="只处理指定日期：YYYYMMDD 或 YYYY-MM-DD（默认处理找到的全部日期）")
    parser.add_argument(
        "--daily-summary",
        action="store_true",
        help="将 --date 对应日期的转写发送到已配置的云端服务并保存日报",
    )
    parser.add_argument(
        "--strategy",
        choices=(WHISPER_STRATEGY,),
        default=WHISPER_STRATEGY,
        help="转写策略（当前仅支持 whisper）",
    )
    args = parser.parse_args(argv)
    try:
        reports = run_daily_batch(
            args.root,
            day=args.date,
            strategy=args.strategy,
            daily_summary=args.daily_summary,
        )
    except DailyBatchError as error:
        print(error, file=sys.stderr)
        return 1
    for report in reports:
        print(f"日报已保存：{report}")
    if not args.daily_summary:
        print("本地转写完成；未请求云端日报。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
