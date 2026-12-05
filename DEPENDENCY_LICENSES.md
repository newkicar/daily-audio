# Python dependency license inventory

The versions below are the resolved candidate runtime set captured from a fresh Windows x64, CPython 3.12.9 environment on 2026-12-05 after installing requirements-cpu.txt. `pip check` reported no broken requirements. The list includes direct Whisper packages and runtime dependencies reported by `pip freeze`; `setuptools` is pinned because PyTorch declares it as a dependency. Packages are installed from PyPI except the CPU-only PyTorch wheel, which uses the official PyTorch CPU index. Wheels are not included in this repository.

The table records package metadata or upstream license references. It does not replace reviewing the exact wheel contents if a wheel or application bundle is redistributed.

| Distribution and pinned version | License record | Source |
|---|---|---|
| certifi==2026.11.20 | MPL-2.0 | [PyPI](https://pypi.org/project/certifi/2026.11.20/) |
| charset-normalizer==3.5.3 | MIT | [PyPI](https://pypi.org/project/charset-normalizer/3.5.3/) |
| colorama==0.4.6 | BSD license | [PyPI](https://pypi.org/project/colorama/0.4.6/) |
| filelock==4.3.2 | MIT | [PyPI](https://pypi.org/project/filelock/4.3.2/) |
| fsspec==2026.9.0 | BSD-3-Clause | [PyPI](https://pypi.org/project/fsspec/2026.9.0/) |
| idna==3.21 | BSD-3-Clause | [PyPI](https://pypi.org/project/idna/3.21/) |
| Jinja2==3.1.6 | BSD-3-Clause | [PyPI](https://pypi.org/project/Jinja2/3.1.6/) |
| llvmlite==0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | [PyPI](https://pypi.org/project/llvmlite/0.50.0/) |
| MarkupSafe==3.0.4 | BSD-3-Clause | [PyPI](https://pypi.org/project/MarkupSafe/3.0.4/) |
| mpmath==1.3.0 | BSD | [PyPI](https://pypi.org/project/mpmath/1.3.0/) |
| more-itertools==11.2.1 | MIT | [PyPI](https://pypi.org/project/more-itertools/11.2.1/) |
| networkx==3.7 | BSD-3-Clause | [PyPI](https://pypi.org/project/networkx/3.7/) |
| numba==0.68.1 | BSD | [PyPI](https://pypi.org/project/numba/0.68.1/) |
| numpy==2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [PyPI](https://pypi.org/project/numpy/2.5.3/) |
| openai-whisper==20250625 | MIT | [PyPI](https://pypi.org/project/openai-whisper/20250625/) · [tagged source](https://github.com/openai/whisper/tree/v20250625) |
| regex==2026.12.2 | Apache-2.0 AND CNRI-Python | [PyPI](https://pypi.org/project/regex/2026.12.2/) |
| requests==2.34.2 | Apache-2.0 | [PyPI](https://pypi.org/project/requests/2.34.2/) |
| setuptools==84.2.1 | MIT | [PyPI](https://pypi.org/project/setuptools/84.2.1/) · [tagged source](https://github.com/pypa/setuptools/tree/v84.2.1) |
| sympy==1.13.1 | BSD | [PyPI](https://pypi.org/project/sympy/1.13.1/) |
| tiktoken==0.14.0 | MIT | [PyPI](https://pypi.org/project/tiktoken/0.14.0/) |
| torch==2.5.1+cpu | BSD-3-Clause; upstream notice may include additional components | [official CPU index](https://download.pytorch.org/whl/cpu/) · [LICENSE](https://github.com/pytorch/pytorch/blob/v2.5.1/LICENSE) · [NOTICE](https://github.com/pytorch/pytorch/blob/v2.5.1/NOTICE) |
| tqdm==4.70.1 | MPL-2.0 AND MIT | [PyPI](https://pypi.org/project/tqdm/4.70.1/) |
| typing_extensions==4.16.0 | PSF-2.0 | [PyPI](https://pypi.org/project/typing_extensions/4.16.0/) |
| urllib3==2.8.0 | MIT | [PyPI](https://pypi.org/project/urllib3/2.8.0/) |

The direct Whisper package requirements are maintained in its [tagged pyproject.toml](https://github.com/openai/whisper/blob/v20250625/pyproject.toml). Linux-specific Triton is not required by this Windows CPU candidate. The package lock includes no FunASR, SenseVoice, kaldiio, ModelScope, or Hugging Face Hub packages.

## MIT notice: OpenAI Whisper

The package is obtained from PyPI and is not copied into this repository. The MIT notice for the pinned source is reproduced here for attribution and is also available in the [upstream license file](https://github.com/openai/whisper/blob/v20250625/LICENSE).

~~~text
MIT License

Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

## MIT notice: tiktoken

~~~text
MIT License

Copyright (c) 2022 OpenAI, Shantanu Jain

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~
