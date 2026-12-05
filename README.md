# DailyAudio local transcription

> **Release status:** v0.2.0 is the current public release. The v0.1.0 release and tag have been withdrawn because we could not verify the rights for its SenseVoice/FunASR runtime. This release uses OpenAI Whisper. Previously downloaded v0.1.0 copies may remain outside this repository. The clean Windows x64, CPython 3.12.9 install and sample run confirm the execution path, not transcription accuracy; no accuracy benchmark has been completed.

DailyAudio transcribes timestamp-named WAV recordings on the local CPU. It can optionally send one selected day's transcripts to a user-configured Chat Completions service to create a Chinese report. Cloud reporting is off unless you pass --daily-summary.

## License and component status

Application source is offered under AGPL-3.0-only within the scope listed in [RIGHTS_SCOPE.md](RIGHTS_SCOPE.md). The Whisper package and its model weights are MIT-licensed by OpenAI. This release pins openai-whisper 20250625 and the small multilingual model, downloaded at runtime and checked by the upstream loader against its embedded SHA-256. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [dependency license inventory](DEPENDENCY_LICENSES.md).

This release does not install FunASR, SenseVoice, FSMN-VAD, ModelScope, Hugging Face Hub, or kaldiio. The SenseVoice maintainer states in [issue #363](https://github.com/QwenAudio/SenseVoice/issues/363) that its commercial-use statement has not been confirmed by the rights holder and that no verified training-data list is available. We withdrew v0.1.0 because we could not verify the rights for that runtime. GitHub history and release assets have been removed from current public references, but copies already downloaded cannot be recalled.

## Requirements

- Windows x64 and CPython 3.12 are the target for this candidate. A fresh install and short synthetic-sample inference passed; the sample is not an accuracy benchmark.
- CPU-only PyTorch is pinned in requirements-cpu.txt. No CUDA runtime is used by the application.
- FFmpeg must be on PATH only if an input WAV is not uncompressed mono PCM16 at 16 kHz. FFmpeg binaries are not included and have separate licenses.
- The first run downloads the Whisper small model, about 500 MB, from the upstream loader. The model is not included in this repository.

## Quick start

Run these commands in PowerShell from a clone of this release. Put recordings in a directory outside the repository.

~~~powershell
python --version
python -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements-cpu.txt

$Data = Join-Path $env:USERPROFILE "DailyAudio"
New-Item -ItemType Directory -Force -Path $Data | Out-Null
Copy-Item ".\examples\synthetic\20300102030405.wav" $Data

& $Python ".\transcribe.py" --root $Data
Get-Content (Join-Path $Data "20300102030405.txt")
~~~

For non-standard WAV input, install an FFmpeg build separately and confirm it is on PATH with ffmpeg -version. The application decodes audio to a temporary PCM file, reads it in bounded windows, and leaves the original recording unchanged.

The CLI accepts files named YYYYMMDDHHMMSS.wav. It writes a same-name .txt next to each recording. The sample audio is fictional and documented in [examples/synthetic/README.md](examples/synthetic/README.md).

## Long recordings and local diagnostics

The application passes windows of up to 300 seconds to Whisper, with 10 seconds of shared audio between adjacent windows. Whisper internally performs its own shorter decoding windows. The app removes repeated text only when word text and Whisper timestamps align inside the shared audio; if alignment is missing or uncertain, it keeps both sides and marks the diagnostic for review.

Set WHISPER_CACHE before the first run to choose a model cache directory. If unset, the upstream Whisper loader uses its default cache.

~~~powershell
$env:WHISPER_CACHE = Join-Path $env:TEMP "DailyAudio-whisper"
& $Python ".\transcribe.py" --root $Data
~~~

Successful runs write a local JSONL diagnostic under the data directory at .scratch/long-audio-segmentation/local. It records window times, durations, counts, and alignment decisions, not transcript text. Failed runs do not replace an existing transcript with partial text.

## Optional daily report

The batch command transcribes locally by default. To send transcripts for one day to a remote service, first copy the blank template to the data directory and fill in the service URL, API key, and model.

~~~powershell
Copy-Item ".\.env.example" (Join-Path $Data ".env")
& $Python ".\batch.py" --root $Data --date 20300102 --daily-summary
~~~

You can also pass OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL, and optionally OPENAI_CONTEXT_TOKENS as environment variables. Environment variables take precedence over the data directory's .env. Do not put credentials in the repository.

The service receives transcript text for the selected day. Long reports may be sent in multiple requests; evidence repair and overview merging may send transcript excerpts and generated summaries again. The service provider, data handling, and retention are determined by the endpoint you configure. Remote endpoints must use HTTPS; HTTP is allowed only for localhost or a loopback IP. The daily report is written as YYYYMMDD.md in the data directory.

Without --daily-summary, no summary request is sent. A date may be omitted for local batch transcription; daily-report mode requires exactly one date. Progress is stored in .daily-audio-progress.json under the data directory so successful transcripts can be reused on a later run.

## Release and verification records

- [Source license scope](RIGHTS_SCOPE.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [Python dependency licenses](DEPENDENCY_LICENSES.md)
- [Candidate verification status](LOCAL_TRANSCRIPTION_VERIFICATION.md)

The v0.1.0 release and tag have been withdrawn. Any new source change requires a fresh archive and hash review before publication.
