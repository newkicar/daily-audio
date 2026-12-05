# Local transcription verification status

Status: a fresh Windows x64, CPython 3.12.9 virtual environment installed `requirements-cpu.txt` on 2026-12-05. `pip check` reported no broken requirements. The resolved package versions are captured in `LOCAL_TRANSCRIPTION_DEPENDENCIES.txt` and the corresponding license records are in `DEPENDENCY_LICENSES.md`. A real CPU inference ran on the fictional sample; the downloaded model hash matched the pinned SHA-256 and the source audio remained unchanged. All 50 regression tests passed.

## Candidate configuration

- Python target: Windows x64, CPython 3.12.
- Package: openai-whisper 20250625.
- Model: multilingual small, pinned upstream SHA-256 `9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794`.
- Device: CPU; language: Chinese; word timestamps enabled.
- Application window size: up to 300 seconds with 10 seconds overlap.
- FFmpeg 6.0 is available in the current workstation PATH; the candidate does not distribute it.
- One sample run returned a non-empty transcript. It contained a recognition error, so this run confirms the execution path only and is not an accuracy benchmark.

## Checks completed

- Clean dependency install completed in a new temporary virtual environment using CPython 3.12.9 x64.
- `pip check` reported no broken requirements.
- Installed package versions were captured with `pip freeze` and compared against the candidate lock files. `setuptools==84.2.1` is included because PyTorch declares it as a dependency.
- The Whisper small model downloaded from the upstream loader; an independent SHA-256 check matched the pinned model hash. The fictional sample produced a transcript and its source-file hash did not change.
- The 50-test regression suite passed, including the FFmpeg decode test, daily batch local-by-default and mock summary cases, and overlap alignment checks.
- A 301-second silent fixture was read in two mocked-ASR windows of 300 and 11 seconds with the configured 10-second overlap.
- `python .engineering-kit/python-style` passed after the Python changes.
- The 26 tracked candidate files match this manifest. Credential-pattern scans found no common provider-token formats. The broad configuration scan only matched test fixture strings in `tests/test_batch.py` and `tests/test_summarize.py`; no `.env`, real recordings, or daily-task Markdown paths are tracked.

## Promotion status

The v0.2.0 GitHub Release is public. Its tag points to an independent root snapshot without v0.1.0 Git ancestry. The v0.1.0 release and tag have been withdrawn because rights for its SenseVoice/FunASR runtime could not be verified. Previously downloaded copies may remain outside this repository. The reviewed ZIP contains the 26 tracked release files; its SHA-256 is recorded in the private release issue.

## Historical v0.1.0

Earlier real-model and ModelScope/Hugging Face results belong to the withdrawn v0.1.0 source and its former SenseVoice/FunASR runtime. They are not evidence for this Whisper release. The v0.1.0 source archive is retained only in a private local audit directory.
