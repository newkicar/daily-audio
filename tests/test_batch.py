import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
import wave
from collections import Counter
from contextlib import contextmanager, redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from batch import DailyBatchError, run_daily_batch
from batch import main as batch_main
from segmentation import SegmentationConfig
from transcribe import (
    WHISPER_STRATEGY,
    TranscriptionError,
)


def create_recording(root, name):
    recording = root / name
    recording.write_bytes(b"wav test data")
    return recording


def write_transcript(recording, content=None):
    transcript = recording.with_suffix(".txt")
    transcript.write_text(content or f"转写：{recording.stem}\n", encoding="utf-8")
    return transcript


@contextmanager
def fake_summary_service(responses=None):
    requests = []
    successful_response = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "overview": "按录音顺序完成当日转写。",
                            "key_points": [],
                            "decisions": [],
                            "todos": [],
                            "remember": [],
                        },
                        ensure_ascii=False,
                    )
                }
            }
        ]
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            requests.append(json.loads(self.rfile.read(length)))
            index = len(requests) - 1
            status, payload = responses[index] if responses and index < len(responses) else (200, successful_response)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@contextmanager
def use_local_env_file():
    with patch.dict(os.environ):
        for key in tuple(os.environ):
            if key.startswith("OPENAI_"):
                del os.environ[key]
        yield


class DailyBatchTests(unittest.TestCase):
    def test_cli_scans_without_a_date_and_passes_the_selected_strategy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            with patch("batch.run_daily_batch", return_value=[]) as run_batch:
                result = batch_main(["--root", str(root), "--strategy", WHISPER_STRATEGY])

            self.assertEqual(result, 0)
            run_batch.assert_called_once_with(
                root,
                day=None,
                strategy=WHISPER_STRATEGY,
                daily_summary=False,
            )

    def test_cli_enables_summary_only_for_the_explicitly_selected_date(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            with patch("batch.run_daily_batch", return_value=[]) as run_batch:
                result = batch_main(
                    ["--root", str(root), "--date", "20350101", "--daily-summary"]
                )

            self.assertEqual(result, 0)
            run_batch.assert_called_once_with(
                root,
                day="20350101",
                strategy="whisper",
                daily_summary=True,
            )

    def test_summary_flag_requires_a_single_selected_date_before_transcribing(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            transcribed = []

            with (
                patch("batch.Path.home", return_value=home),
                self.assertRaisesRegex(DailyBatchError, "--date"),
            ):
                run_daily_batch(
                    daily_summary=True,
                    transcriber=lambda path: transcribed.append(path),
                )

            self.assertEqual(transcribed, [])
            self.assertFalse((home / "DailyAudio").exists())

    def test_windows_launcher_forwards_batch_cli_options(self):
        launcher = Path(__file__).resolve().parents[1] / "daily-audio.bat"
        launcher_text = launcher.read_text(encoding="utf-8")

        result = subprocess.run(
            f'"{launcher}" --help',
            capture_output=True,
            check=False,
            shell=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--daily-summary", result.stdout)
        self.assertIn("--date", result.stdout)
        self.assertIn(r".venv\Scripts\python.exe", launcher_text)

    def test_default_batch_only_transcribes_without_contacting_summary_service(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            transcribed = []

            def transcriber(path):
                transcribed.append(path)
                return write_transcript(path, "合成转写正文")

            with fake_summary_service() as (base_url, requests):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                reports = run_daily_batch(root, transcriber=transcriber, retry_delay=0)

            self.assertEqual(transcribed, [recording])
            self.assertEqual(reports, [])
            self.assertEqual(requests, [])
            self.assertFalse((root / "20350101.md").exists())

    def test_default_external_data_directory_is_created_without_cloud_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            data_root = home / "DailyAudio"

            with patch("batch.Path.home", return_value=home):
                reports = run_daily_batch()

            self.assertTrue(data_root.is_dir())
            self.assertEqual(reports, [])

    def test_cli_creates_default_external_data_directory_without_cloud_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            data_root = home / "DailyAudio"

            with patch("batch.Path.home", return_value=home):
                result = batch_main([])

            self.assertEqual(result, 0)
            self.assertTrue(data_root.is_dir())

    def test_opt_in_summary_sends_only_the_selected_days_transcripts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_recording(root, "20350102100000.WAV")
            second = create_recording(root, "20350101140000.wav")
            first = create_recording(root, "20350101090000.WAV")
            transcribed = []

            def transcriber(recording):
                transcribed.append(recording)
                return write_transcript(recording)

            with fake_summary_service() as (base_url, requests):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                with use_local_env_file():
                    reports = run_daily_batch(
                        root,
                        day="20350101",
                        daily_summary=True,
                        transcriber=transcriber,
                        retry_delay=0,
                    )

                self.assertEqual(transcribed, [first, second])
                self.assertEqual(reports, [root / "20350101.md"])
                self.assertTrue(all(path.with_suffix(".txt").is_file() for path in transcribed))
                self.assertIn("按录音顺序完成当日转写。", reports[0].read_text(encoding="utf-8"))
                self.assertEqual(
                    requests[0]["messages"][1]["content"],
                    "转写：20350101090000\n\n\n转写：20350101140000\n",
                )
                self.assertEqual(len(requests), 1)
                self.assertNotIn("20350102", requests[0]["messages"][1]["content"])

                with use_local_env_file():
                    run_daily_batch(
                        root,
                        day="2035-01-01",
                        daily_summary=True,
                        transcriber=transcriber,
                        retry_delay=0,
                    )

                self.assertEqual(transcribed, [first, second])
                self.assertEqual(len(requests), 2)

    def test_retries_asr_and_resumes_after_exhaustion_without_publishing_partial_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = create_recording(root, "20350101090000.wav")
            second = create_recording(root, "20350101140000.wav")
            attempts = Counter()
            summarized = []

            def transcriber(recording):
                attempts[recording.name] += 1
                if recording == first and attempts[recording.name] == 1:
                    raise TranscriptionError("临时 ASR 错误", retryable=True)
                if recording == second and attempts[recording.name] <= 2:
                    raise TranscriptionError("ASR 暂不可用", retryable=True)
                return write_transcript(recording)

            def summarizer(day, project_root):
                summarized.append(day)
                report = project_root / f"{day}.md"
                report.write_text("完整日报\n", encoding="utf-8")
                return report

            with self.assertRaisesRegex(DailyBatchError, "2 次尝试"):
                run_daily_batch(
                    root,
                    day="20350101",
                    daily_summary=True,
                    transcriber=transcriber,
                    summarizer=summarizer,
                    max_attempts=2,
                    retry_delay=0,
                )

            self.assertEqual(attempts, {first.name: 2, second.name: 2})
            self.assertTrue(first.with_suffix(".txt").is_file())
            self.assertFalse(second.with_suffix(".txt").exists())
            self.assertFalse((root / "20350101.md").exists())
            self.assertEqual(summarized, [])

            run_daily_batch(
                root,
                day="20350101",
                daily_summary=True,
                transcriber=transcriber,
                summarizer=summarizer,
                max_attempts=2,
                retry_delay=0,
            )

            self.assertEqual(attempts, {first.name: 2, second.name: 3})
            self.assertEqual(summarized, ["20350101"])
            self.assertTrue((root / "20350101.md").is_file())

    def test_retries_cloud_http_failures_and_resumes_at_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            transcribed = []
            transcript_marker = "PRIVATE_BATCH_TRANSCRIPT_MARKER"
            key_marker = "PRIVATE_BATCH_API_KEY_MARKER"
            service_marker = "PRIVATE_BATCH_SERVICE_MARKER"

            def transcriber(path):
                transcribed.append(path)
                return write_transcript(path, transcript_marker)

            responses = [
                (503, {"error": {"message": f"{service_marker} {key_marker} {transcript_marker}"}}),
                (503, {"error": {"message": f"{service_marker} {key_marker} {transcript_marker}"}}),
            ]
            with fake_summary_service(responses) as (base_url, requests):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\n"
                    f"OPENAI_API_KEY={key_marker}\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                error_output = io.StringIO()
                with (
                    use_local_env_file(),
                    redirect_stderr(error_output),
                    self.assertRaisesRegex(DailyBatchError, "2 次尝试") as raised,
                ):
                    run_daily_batch(
                        root,
                        day="20350101",
                        daily_summary=True,
                        transcriber=transcriber,
                        max_attempts=2,
                        retry_delay=0,
                    )

                emitted = str(raised.exception) + error_output.getvalue()
                for marker in (transcript_marker, key_marker, service_marker):
                    self.assertNotIn(marker, emitted)

                self.assertEqual(transcribed, [recording])
                self.assertEqual(len(requests), 2)
                self.assertTrue(recording.with_suffix(".txt").is_file())
                self.assertFalse((root / "20350101.md").exists())

                with use_local_env_file():
                    reports = run_daily_batch(
                        root,
                        day="20350101",
                        daily_summary=True,
                        transcriber=transcriber,
                        max_attempts=2,
                        retry_delay=0,
                    )

                self.assertEqual(transcribed, [recording])
                self.assertEqual(len(requests), 3)
                self.assertEqual(reports, [root / "20350101.md"])
                self.assertIn("按录音顺序完成当日转写。", reports[0].read_text(encoding="utf-8"))

    def test_does_not_retry_a_permanent_cloud_http_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            responses = [(400, {"error": {"message": "invalid request"}})]

            def transcriber(path):
                return write_transcript(path)

            with fake_summary_service(responses) as (base_url, requests):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                with use_local_env_file(), self.assertRaisesRegex(DailyBatchError, "HTTP 400"):
                    run_daily_batch(
                        root,
                        day="20350101",
                        daily_summary=True,
                        transcriber=transcriber,
                        max_attempts=3,
                        retry_delay=0,
                    )

                self.assertEqual(len(requests), 1)
                self.assertTrue(recording.with_suffix(".txt").is_file())
                self.assertFalse((root / "20350101.md").exists())

    def test_retranscribes_when_source_recording_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            transcribed = []

            def transcriber(path):
                transcribed.append(path)
                return write_transcript(path, f"版本 {len(transcribed)}")

            def summarizer(day, project_root):
                report = project_root / f"{day}.md"
                report.write_text("日报\n", encoding="utf-8")
                return report

            run_daily_batch(root, transcriber=transcriber, summarizer=summarizer, retry_delay=0)
            recording.write_bytes(b"changed wav test data")
            run_daily_batch(root, transcriber=transcriber, summarizer=summarizer, retry_delay=0)

            self.assertEqual(transcribed, [recording, recording])
            self.assertEqual(recording.with_suffix(".txt").read_text(encoding="utf-8"), "版本 2")

    def test_cache_tracks_window_settings_and_switching_back_retranscribes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            transcribed = []

            def transcriber(path):
                transcribed.append(path)
                return write_transcript(path, f"版本 {len(transcribed)}")

            def summarizer(day, project_root):
                report = project_root / f"{day}.md"
                report.write_text("日报\n", encoding="utf-8")
                return report

            run_daily_batch(
                root,
                transcriber=transcriber,
                summarizer=summarizer,
                retry_delay=0,
            )
            run_daily_batch(
                root,
                segmentation_config=SegmentationConfig(window_seconds=120, overlap_seconds=5),
                transcriber=transcriber,
                summarizer=summarizer,
                retry_delay=0,
            )
            run_daily_batch(
                root,
                segmentation_config=SegmentationConfig(window_seconds=120, overlap_seconds=5),
                transcriber=transcriber,
                summarizer=summarizer,
                retry_delay=0,
            )
            run_daily_batch(
                root,
                transcriber=transcriber,
                summarizer=summarizer,
                retry_delay=0,
            )

            self.assertEqual(transcribed, [recording, recording, recording])
            self.assertEqual(recording.with_suffix(".txt").read_text(encoding="utf-8"), "版本 3")

    def test_retranscribes_legacy_progress_entry_without_strategy_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = create_recording(root, "20350101090000.wav")
            transcribed = []

            def transcriber(path):
                transcribed.append(path)
                return write_transcript(path, f"版本 {len(transcribed)}")

            def summarizer(day, project_root):
                report = project_root / f"{day}.md"
                report.write_text("日报\n", encoding="utf-8")
                return report

            run_daily_batch(root, transcriber=transcriber, summarizer=summarizer, retry_delay=0)

            progress_path = root / ".daily-audio-progress.json"
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            progress["recordings"][recording.name].pop("transcription_signature")
            progress_path.write_text(json.dumps(progress), encoding="utf-8")

            run_daily_batch(root, transcriber=transcriber, summarizer=summarizer, retry_delay=0)

            self.assertEqual(transcribed, [recording, recording])
            self.assertEqual(recording.with_suffix(".txt").read_text(encoding="utf-8"), "版本 2")

    def test_whisper_failure_preserves_existing_transcript_and_skips_daily_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root / "20350101090000.wav"
            with wave.open(str(recording), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b"\0\0" * 120 * 16000)
            transcript = write_transcript(recording, "之前成功的转写\n")
            summarized = []

            class FailOnSecondWindowModel:
                def __init__(self):
                    self.calls = 0

                def transcribe(self, audio, **kwargs):
                    self.calls += 1
                    if self.calls == 2:
                        raise RuntimeError("second window failed")
                    return {"text": "第一窗完整文本", "segments": []}

            def summarizer(day, project_root):
                summarized.append(day)
                report = project_root / f"{day}.md"
                report.write_text("不应生成\n", encoding="utf-8")
                return report

            asr = FailOnSecondWindowModel()
            with (
                patch("batch.load_local_model", return_value=asr),
                self.assertRaisesRegex(DailyBatchError, WHISPER_STRATEGY),
            ):
                run_daily_batch(
                    root,
                    day="20350101",
                    strategy=WHISPER_STRATEGY,
                    segmentation_config=SegmentationConfig(window_seconds=60, overlap_seconds=5),
                    daily_summary=True,
                    summarizer=summarizer,
                    retry_delay=0,
                )

            self.assertEqual(asr.calls, 2)
            self.assertEqual(transcript.read_text(encoding="utf-8"), "之前成功的转写\n")
            self.assertFalse((root / "20350101.md").exists())
            self.assertFalse((root / ".daily-audio-progress.json").exists())
            self.assertEqual(summarized, [])


if __name__ == "__main__":
    unittest.main()
