# Third-party notices

This release uses OpenAI Whisper for local transcription. It does not bundle third-party Python wheels, Whisper model files, FFmpeg binaries, or the synthetic audio generator and its model weights. This notice records the external components used or obtained at runtime. Review the exact component terms before redistributing any of those assets.

## OpenAI Whisper source package and model

This release pins openai-whisper 20250625, source tag v20250625, and the multilingual small model. The upstream README states that Whisper code and model weights are released under the MIT License. Its CPU loader obtains the model from an OpenAI-controlled download URL containing the expected SHA-256 and checks the downloaded file against that value before using it.

- Source release: [openai/whisper v20250625](https://github.com/openai/whisper/tree/v20250625)
- License: [MIT](https://github.com/openai/whisper/blob/v20250625/LICENSE)
- Model documentation: [Whisper README at v20250625](https://github.com/openai/whisper/blob/v20250625/README.md)
- Pinned small model SHA-256: 9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794
- Official model URL used by the upstream loader: https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt

The model weights are downloaded at runtime and are not committed to this repository. The pinned source and the model license statements are the evidence used for this release; this repository does not make a separate claim about training-data rights or grant rights beyond the upstream MIT terms.

The full MIT notices for openai-whisper and tiktoken are included in [DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md). Other Python package sources and license records are listed there. The selected Windows CPU dependency pins are not bundled as wheel files.

## FFmpeg

The application invokes FFmpeg from PATH only when an input WAV is not mono, 16 kHz, uncompressed PCM16. The program stores normalized PCM in a temporary file and does not rewrite the recording. This repository does not distribute an FFmpeg binary. FFmpeg builds can have different enabled components and license obligations; obtain and review the license for the exact build you install. See the [FFmpeg legal page](https://ffmpeg.org/legal.html) and [download page](https://ffmpeg.org/download.html).

## Synthetic example audio

The fictional example at examples/synthetic/20300102030405.wav is declared by the maintainer under CC BY 4.0. Its source and attribution details, including the Piper voice and Hi-Fi TTS dataset references, are documented in [examples/synthetic/README.md](examples/synthetic/README.md). Piper binaries, voice weights, and training data are not bundled here. This project declaration does not represent Piper's grant of rights in the generated audio or independently resolve every right in the model training chain.

## Withdrawal of v0.1.0

The v0.1.0 GitHub release and tag were withdrawn because we could not verify the rights for the SenseVoice/FunASR runtime and kaldiio dependency in that release. In [SenseVoice issue #363](https://github.com/QwenAudio/SenseVoice/issues/363), a maintainer says the commercial-use statement for the weights has not been confirmed by the rights holder and no verified training-data list is available. That issue does not grant rights to this project. The v0.1.0 source is excluded from this release and retained only in a private local audit archive. Copies or clones obtained before withdrawal may remain outside this repository.
