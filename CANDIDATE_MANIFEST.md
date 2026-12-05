# Release manifest: Whisper v0.2.0

Status: public v0.2.0 release. The v0.1.0 release and tag were withdrawn because we could not verify the rights for its SenseVoice/FunASR runtime. The v0.2.0 source is published as an independent root snapshot without v0.1.0 Git ancestry. Previously downloaded v0.1.0 copies may remain outside this repository. A fresh Windows x64, CPython 3.12.9 install passed, live sample inference passed, and all 50 regression tests passed. See LOCAL_TRANSCRIPTION_VERIFICATION.md for verification limits.

The release replaces the prior SenseVoice/FunASR runtime with OpenAI Whisper v20250625 and its MIT-licensed small model. The runtime does not install or call kaldiio, FunASR, SenseVoice, FSMN-VAD, ModelScope, or Hugging Face Hub. The withdrawn v0.1.0 source is excluded from this release and retained only in a private local audit archive.

The maintainer-approved application source scope is listed in RIGHTS_SCOPE.md. AGPL-3.0-only applies to the project source within that scope. The synthetic audio sample is declared separately under CC BY 4.0 with attribution in examples/synthetic/README.md. Third-party terms are listed in THIRD_PARTY_NOTICES.md and DEPENDENCY_LICENSES.md. Generated-code provenance is not known in full; the source review cannot rule out other similarities.

Public Git author: Thomas <46439481+newkicar@users.noreply.github.com>.

## Candidate files

| Path | Purpose |
|---|---|
| .env.example | Blank optional daily-report configuration template. |
| .gitignore | Excludes local credentials, audio, outputs, state, diagnostics, caches, and virtual environments; allows the documented synthetic fixture. |
| CANDIDATE_MANIFEST.md | This inventory and verification status. |
| COPYRIGHT.md | Project copyright and license boundary. |
| DEPENDENCY_LICENSES.md | Pinned Whisper runtime dependency license inventory and MIT notices. |
| LICENSE | AGPL-3.0-only text. |
| LOCAL_TRANSCRIPTION_DEPENDENCIES.txt | Resolved candidate runtime package set captured from a fresh installation. |
| LOCAL_TRANSCRIPTION_VERIFICATION.md | Explicit candidate verification status and remaining release checks. |
| NETWORK_SOURCE.md | Summary of the AGPL network-source condition. |
| README.md | Candidate quick start, component status, data handling, and optional daily report instructions. |
| RIGHTS_SCOPE.md | Project source scope and exclusions. |
| THIRD_PARTY_NOTICES.md | Whisper, model, FFmpeg, sample, and v0.1.0 withdrawal notice. |
| batch.py | Local daily batch processing and opt-in summary entry point. |
| daily-audio.bat | Windows launcher for batch.py. |
| examples/synthetic/20300102030405.wav | Fictional example recording, separately declared under CC BY 4.0. |
| examples/synthetic/README.md | Synthetic sample content, source, and attribution. |
| requirements-cpu.txt | Exact CPU runtime package pins verified by a clean installation. |
| retry_policy.py | Retryable transport failure classification. |
| segmentation.py | Bounded fixed-window planning and conservative overlap merge. |
| segmented_transcription.py | Bounded PCM input, Whisper calls, timestamp alignment, and diagnostics. |
| summarize.py | Optional Chat Completions compatible daily report flow. |
| tests/test_batch.py | Regression cases for the batch flow and local-by-default behavior. |
| tests/test_segmentation.py | Regression cases for windows, timestamp alignment, and overlap merge. |
| tests/test_summarize.py | Regression cases for opt-in remote summary behavior. |
| tests/test_transcribe.py | Regression cases for Whisper loading and transcript writes. |
| transcribe.py | Local Whisper CPU model loading and timestamp-named WAV transcription. |

## Excluded content

- Compare utility and tests that loaded FunASR/SenseVoice, plus their optional dependency file.
- Real recordings, transcripts, daily reports, progress data, credentials, local configuration, logs, caches, model weights, Python wheels, FFmpeg binaries, Piper assets, private research documents, and the private workspace Git history.
- Any files outside the candidate root and the explicit file list above.

## Review limits

The v0.1.0 candidate was audited separately before withdrawal. This release changes the transcription implementation, tests, dependency pins, license notices, and README. A fresh install, dependency check, live inference on the fictional sample, regression suite, FFmpeg decode case, and mocked 301-second window check passed. The required Python style check passed. The final source review and archive inventory are complete. The current archive hash is recorded in the private release issue.
