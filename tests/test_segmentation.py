import tempfile
import unittest
import wave
from pathlib import Path
from shutil import which

import numpy as np

from segmentation import (
    AlignedToken,
    SegmentationConfig,
    TranscriptChunk,
    build_fixed_windows,
    merge_chunks,
)
from segmented_transcription import AudioSource, AudioSourceError, aligned_tokens


class WindowPlanningTests(unittest.TestCase):
    def test_fixed_windows_cover_audio_with_shared_overlap(self):
        config = SegmentationConfig(window_seconds=30, overlap_seconds=2)

        windows = build_fixed_windows(70 * 16000, config)

        self.assertEqual(
            [(item.input_start_sample, item.input_end_sample) for item in windows],
            [(0, 30 * 16000), (28 * 16000, 58 * 16000), (56 * 16000, 70 * 16000)],
        )
        self.assertEqual(
            [(item.core_start_sample, item.core_end_sample) for item in windows],
            [(0, 29 * 16000), (29 * 16000, 57 * 16000), (57 * 16000, 70 * 16000)],
        )

    def test_default_windows_are_bounded_and_overlap_by_ten_seconds(self):
        windows = build_fixed_windows(610 * 16000)

        self.assertEqual(windows[0].input_end_sample, 300 * 16000)
        self.assertEqual(windows[1].input_start_sample, 290 * 16000)
        self.assertLessEqual(
            max(item.input_end_sample - item.input_start_sample for item in windows),
            300 * 16000,
        )

    def test_invalid_window_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            build_fixed_windows(10_000, SegmentationConfig(window_seconds=10, overlap_seconds=10))


class OverlapMergeTests(unittest.TestCase):
    def test_forced_overlap_removes_only_aligned_chinese_and_english_text(self):
        left = TranscriptChunk(
            "我说 Hello, ",
            (
                AlignedToken("我说", 57000, 58000, 0, 2),
                AlignedToken("Hello", 58100, 59000, 3, 8),
            ),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "我说，hello world",
            (
                AlignedToken("我说", 57000, 58000, 0, 2),
                AlignedToken("hello", 58100, 59000, 3, 8),
                AlignedToken("world", 59500, 60000, 9, 14),
            ),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "我说 Hello, world")
        self.assertEqual(decisions[1].matched_tokens, 2)
        self.assertEqual(decisions[1].reason, "aligned_duplicate")

    def test_same_words_at_different_times_are_preserved(self):
        left = TranscriptChunk(
            "好",
            (AlignedToken("好", 57000, 57500, 0, 1),),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "好",
            (AlignedToken("好", 58200, 58800, 0, 1),),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "好好")
        self.assertEqual(decisions[1].matched_tokens, 0)

    def test_one_character_duplicate_at_the_same_time_is_removed(self):
        left = TranscriptChunk(
            "好",
            (AlignedToken("好", 57000, 57500, 0, 1),),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "好",
            (AlignedToken("好", 57000, 57500, 0, 1),),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "好")
        self.assertEqual(decisions[1].matched_tokens, 1)
        self.assertEqual(decisions[1].reason, "aligned_duplicate")
        self.assertFalse(decisions[1].review_required)

    def test_same_phrase_at_different_times_inside_overlap_is_flagged(self):
        left = TranscriptChunk(
            "没事",
            (AlignedToken("没事", 57000, 57500, 0, 2),),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "没事",
            (AlignedToken("没事", 58200, 58800, 0, 2),),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "没事没事")
        self.assertEqual(decisions[1].reason, "timestamp_mismatch")
        self.assertTrue(decisions[1].review_required)

    def test_untrusted_timestamps_do_not_remove_matching_text(self):
        left = TranscriptChunk(
            "重复",
            (AlignedToken("重复", 57000, 57500, 0, 2),),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "重复",
            (AlignedToken("重复", float("nan"), 58000, 0, 2),),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "重复重复")
        self.assertEqual(decisions[1].reason, "untrusted_timestamps")
        self.assertTrue(decisions[1].review_required)

    def test_different_overlapping_text_is_kept_for_review(self):
        left = TranscriptChunk(
            "天气",
            (AlignedToken("天气", 57000, 57500, 0, 2),),
            56 * 16000,
            59 * 16000,
            "first_window",
        )
        right = TranscriptChunk(
            "好吧",
            (AlignedToken("好吧", 57000, 57500, 0, 2),),
            57 * 16000,
            60 * 16000,
            "forced_limit",
        )

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "天气好吧")
        self.assertEqual(decisions[1].reason, "text_mismatch")
        self.assertTrue(decisions[1].review_required)

    def test_missing_times_keep_both_sides_of_overlap(self):
        left = TranscriptChunk("重复", None, 56 * 16000, 59 * 16000, "first_window")
        right = TranscriptChunk("重复", None, 57 * 16000, 60 * 16000, "forced_limit")

        merged, decisions = merge_chunks([left, right])

        self.assertEqual(merged, "重复重复")
        self.assertEqual(decisions[1].reason, "missing_timestamps")
        self.assertTrue(decisions[1].review_required)

    def test_word_timestamps_map_to_postprocessed_surface_with_punctuation(self):
        tokens = aligned_tokens(
            {
                "text": "你好， Hello",
                "segments": [
                    {
                        "words": [
                            {"word": "你好", "start": 0.1, "end": 0.3},
                            {"word": " Hello", "start": 0.4, "end": 0.6},
                        ]
                    }
                ],
            },
            16000,
        )

        self.assertEqual(tokens[0].char_start, 0)
        self.assertEqual(tokens[0].char_end, 2)
        self.assertEqual(tokens[1].char_start, 4)
        self.assertEqual(tokens[1].char_end, 9)
        self.assertEqual(tokens[1].start_ms, 1400)

    def test_valid_word_timestamps_enable_alignment(self):
        tokens = aligned_tokens(
            {
                "text": "你好",
                "segments": [{"words": [{"word": "你好", "start": 0, "end": 0.1}]}],
            },
            0,
        )

        self.assertIsNotNone(tokens)


class AudioInputTests(unittest.TestCase):
    def test_audio_source_reads_only_requested_pcm16_wav_samples(self):
        expected = np.array([0, 8192, -8192, 16384, -16384], dtype="<i2")
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "synthetic.wav"
            with wave.open(str(recording), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(expected.tobytes())

            with AudioSource(recording) as source:
                audio = source.read(1, 4)

        np.testing.assert_allclose(audio, expected[1:4].astype(np.float32) / 32768.0)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required to exercise WAV normalization")
    def test_audio_source_decodes_nonstandard_wav_in_bounded_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "nonstandard.wav"
            with wave.open(str(recording), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(22_050)
                output.writeframes(bytes(22_050 * 2))

            with AudioSource(recording) as source:
                audio = source.read(120, 320)
                self.assertEqual(source.total_samples, 16_000)
                self.assertEqual(source.source_format, "ffmpeg-normalized-pcm16")

            self.assertEqual(len(audio), 200)

    def test_audio_source_reports_invalid_wav_decode_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "invalid.wav"
            recording.write_bytes(b"not a valid WAV")

            with self.assertRaises(AudioSourceError) as error:
                AudioSource(recording)

        self.assertRegex(str(error.exception), "FFmpeg|解码")


if __name__ == "__main__":
    unittest.main()
