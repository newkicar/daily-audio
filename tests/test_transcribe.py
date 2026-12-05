import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from segmentation import SegmentationConfig
from transcribe import (
    CPU_THREADS,
    MODEL_NAME,
    MODEL_SHA256,
    TRANSCRIPTION_SIGNATURE,
    WHISPER_STRATEGY,
    WHISPER_VERSION,
    TranscriptionError,
    load_local_model,
    transcribe_recording,
    transcribe_wavs,
    transcription_signature,
)
from transcribe import main as transcribe_main


class FakeModel:
    def __init__(self, failure=None, failure_on_call=None):
        self.inputs = []
        self.failure = failure
        self.failure_on_call = failure_on_call

    def transcribe(self, audio, **kwargs):
        self.inputs.append((audio, kwargs))
        if self.failure is not None or len(self.inputs) == self.failure_on_call:
            raise self.failure or RuntimeError("second window failed")
        return {"text": "完整转写", "segments": []}


def create_short_wav(path):
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\0\0" * 160)


def create_long_wav(path, seconds=3):
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\0\0" * seconds * 16000)


class TranscribeWavsTests(unittest.TestCase):
    def test_model_loader_selects_versioned_cpu_whisper_and_optional_cache(self):
        model = object()
        fake_torch = SimpleNamespace(set_num_threads=Mock())
        fake_whisper = SimpleNamespace(
            __version__=WHISPER_VERSION,
            load_model=Mock(return_value=model),
        )

        with (
            patch.dict("sys.modules", {"torch": fake_torch, "whisper": fake_whisper}),
            patch.dict(os.environ, {"WHISPER_CACHE": "C:\\model-cache"}),
        ):
            loaded = load_local_model()

        self.assertIs(loaded, model)
        fake_torch.set_num_threads.assert_called_once_with(CPU_THREADS)
        fake_whisper.load_model.assert_called_once_with(
            MODEL_NAME,
            device="cpu",
            download_root="C:\\model-cache",
        )

    def test_model_loader_rejects_an_unpinned_package_version(self):
        fake_torch = SimpleNamespace(set_num_threads=Mock())
        fake_whisper = SimpleNamespace(__version__="0", load_model=Mock())

        with (
            patch.dict("sys.modules", {"torch": fake_torch, "whisper": fake_whisper}),
            self.assertRaisesRegex(TranscriptionError, WHISPER_VERSION),
        ):
            load_local_model()

        fake_whisper.load_model.assert_not_called()

    def test_cli_selects_whisper_without_requesting_a_date(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.wav").write_bytes(b"wav")
            model = object()

            with (
                patch("transcribe.load_local_model", return_value=model) as load_model,
                patch("transcribe.transcribe_wavs", return_value=[]) as transcribe,
            ):
                result = transcribe_main(["--root", str(root), "--strategy", WHISPER_STRATEGY])

            self.assertEqual(result, 0)
            load_model.assert_called_once_with(WHISPER_STRATEGY)
            transcribe.assert_called_once_with(root, model, strategy=WHISPER_STRATEGY)

    def test_cli_writes_to_external_data_directory_and_preserves_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root / "20300102030405.wav"
            create_short_wav(recording)
            original_audio = recording.read_bytes()
            model = FakeModel()

            with patch("transcribe.load_local_model", return_value=model):
                result = transcribe_main(["--root", str(root)])

            transcript = recording.with_suffix(".txt")
            self.assertEqual(result, 0)
            self.assertEqual(recording.read_bytes(), original_audio)
            self.assertIsInstance(model.inputs[0][0], np.ndarray)
            self.assertEqual(len(model.inputs[0][0]), 160)
            self.assertEqual(model.inputs[0][1]["language"], "zh")
            self.assertFalse(model.inputs[0][1]["fp16"])
            self.assertTrue(model.inputs[0][1]["word_timestamps"])
            self.assertEqual(transcript.read_text(encoding="utf-8"), "完整转写\n")
            diagnostic = next((root / ".scratch" / "long-audio-segmentation" / "local").glob("*.jsonl"))
            record = json.loads(diagnostic.read_text(encoding="utf-8"))
            self.assertNotIn("text", record)
            self.assertNotIn("raw_result", record)

    def test_segmentation_diagnostics_do_not_include_overlap_transcript_text(self):
        class OverlapModel:
            def __init__(self):
                self.results = [
                    {
                        "text": "甲重复",
                        "segments": [
                            {
                                "words": [
                                    {"word": "甲", "start": 0.1, "end": 0.2},
                                    {"word": "重复", "start": 1.6, "end": 1.8},
                                ]
                            }
                        ],
                    },
                    {
                        "text": "重复乙",
                        "segments": [
                            {
                                "words": [
                                    {"word": "重复", "start": 0.6, "end": 0.8},
                                    {"word": "乙", "start": 0.9, "end": 1.0},
                                ]
                            }
                        ],
                    },
                ]

            def transcribe(self, audio, **kwargs):
                return self.results.pop(0)

        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "20300102030405.wav"
            create_long_wav(recording, seconds=3)

            transcript_path = transcribe_recording(
                recording,
                OverlapModel(),
                segmentation_config=SegmentationConfig(window_seconds=2, overlap_seconds=1),
            )

            self.assertEqual(transcript_path.read_text(encoding="utf-8"), "甲重复乙\n")
            diagnostic = next((recording.parent / ".scratch" / "long-audio-segmentation" / "local").glob("*.jsonl"))
            content = diagnostic.read_text(encoding="utf-8")
            self.assertNotIn("甲", content)
            self.assertNotIn("重复", content)
            self.assertNotIn("乙", content)
            self.assertNotIn("removed_text", content)

    def test_sorts_named_recordings_and_writes_transcripts_next_to_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            later_day = root / "20350102090000.WAV"
            second = root / "20350101140000.wav"
            first = root / "20350101090000.WAV"
            ignored = root / "notes.wav"
            invalid_date = root / "20350101259999.wav"
            for path in (later_day, second, first, ignored, invalid_date):
                create_short_wav(path)

            model = FakeModel()
            outputs = transcribe_wavs(root, model)

            self.assertEqual(len(model.inputs), 3)
            self.assertEqual(
                outputs,
                [first.with_suffix(".txt"), second.with_suffix(".txt"), later_day.with_suffix(".txt")],
            )
            self.assertTrue(all(path.exists() for path in (first, second, later_day)))
            self.assertFalse(ignored.with_suffix(".txt").exists())
            self.assertFalse(invalid_date.with_suffix(".txt").exists())

    def test_reports_model_failure_and_does_not_write_a_partial_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "20350101090000.WAV"
            create_short_wav(recording)

            with self.assertRaises(TranscriptionError) as error:
                transcribe_wavs(recording.parent, FakeModel(RuntimeError("weights unavailable")))

            self.assertIn(recording.name, str(error.exception))
            self.assertIn("weights unavailable", str(error.exception))
            self.assertFalse(error.exception.retryable)
            self.assertFalse(recording.with_suffix(".txt").exists())
            self.assertTrue(recording.exists())

    def test_marks_a_temporary_timeout_as_retryable(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "20350101090000.WAV"
            create_short_wav(recording)

            with self.assertRaises(TranscriptionError) as error:
                transcribe_wavs(recording.parent, FakeModel(TimeoutError("ASR timed out")))

            self.assertTrue(error.exception.retryable)
            self.assertFalse(recording.with_suffix(".txt").exists())

    def test_window_failure_preserves_previous_transcript_and_does_not_write_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "20350101090000.wav"
            create_long_wav(recording)
            transcript = recording.with_suffix(".txt")
            transcript.write_text("之前成功的转写\n", encoding="utf-8")
            model = FakeModel(failure_on_call=2)
            config = SegmentationConfig(window_seconds=2, overlap_seconds=0.5)

            with self.assertRaises(TranscriptionError) as error:
                transcribe_recording(recording, model, segmentation_config=config)

            self.assertIn(WHISPER_STRATEGY, str(error.exception))
            self.assertEqual(len(model.inputs), 2)
            self.assertEqual(transcript.read_text(encoding="utf-8"), "之前成功的转写\n")
            self.assertFalse(transcript.with_name(transcript.name + ".tmp").exists())
            diagnostic_root = recording.parent / ".scratch" / "long-audio-segmentation" / "local"
            self.assertFalse(diagnostic_root.exists())

    def test_transcription_signature_tracks_model_hash_and_window_settings(self):
        adjusted_signature = transcription_signature(
            WHISPER_STRATEGY,
            SegmentationConfig(window_seconds=44, overlap_seconds=5),
        )

        self.assertIn(MODEL_SHA256, TRANSCRIPTION_SIGNATURE)
        self.assertNotEqual(TRANSCRIPTION_SIGNATURE, adjusted_signature)


if __name__ == "__main__":
    unittest.main()
