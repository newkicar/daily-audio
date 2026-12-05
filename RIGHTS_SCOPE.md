# Source license scope

This v0.2.0 release uses the Whisper transcription runtime and is published from an independent root snapshot without v0.1.0 Git ancestry. The v0.1.0 release and tag were withdrawn because the rights for its SenseVoice/FunASR runtime could not be verified. Previously downloaded copies may remain outside this repository.

The project-authored application source, tests, and documentation listed in CANDIDATE_MANIFEST.md are offered under AGPL-3.0-only. The license text is in LICENSE. Third-party material retains its own notices and license. See THIRD_PARTY_NOTICES.md and DEPENDENCY_LICENSES.md.

## Python application modules

- batch.py
- retry_policy.py
- segmentation.py
- segmented_transcription.py
- summarize.py
- transcribe.py

## Tests

- tests/test_batch.py
- tests/test_segmentation.py
- tests/test_summarize.py
- tests/test_transcribe.py

## Other project files

- daily-audio.bat
- .env.example, with blank configuration values only
- LICENSE, COPYRIGHT.md, NETWORK_SOURCE.md, README.md, and the project-authored release documentation listed in CANDIDATE_MANIFEST.md

The fictional audio file examples/synthetic/20300102030405.wav is separately declared under CC BY 4.0. Its attribution and provenance are in examples/synthetic/README.md.

## Exclusions

- The withdrawn v0.1.0 source and its SenseVoice/FunASR runtime are not included in this release.
- No SenseVoice, FunASR, FSMN-VAD, ModelScope, Hugging Face Hub, or kaldiio runtime or comparison tool is included in this candidate.
- Recordings, transcripts, daily reports, progress state, credentials, local configuration, logs, caches, Python wheels, model weights, FFmpeg binaries, Piper binaries, private research documents, and the private workspace's Git history are excluded.
- The synthetic sample's audio is the only audio file in the candidate.

This scope describes the v0.2.0 release files. Recheck the file inventory and notices before publishing any changed source archive.
