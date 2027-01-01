# Third-party notices

Ship this file with every binary.

The built-in model (`model/dash.model`) is a linear projection fitted to DASH descriptors of 2,578 COCO (Common Objects in Context) val2017 photos. No image is included. The photos carry the Flickr licenses of their uploaders, which differ.

| part | where | license |
|---|---|---|
| the first public DASH, `dashcv` 0.2 | `core/`, changed as listed in `core/README.md`; `model/dash.model` is its `model.npz` in another format | MIT, `core/LICENSE.dashcv`. Copyright Amir Pourshafiee |
| [SIMDe](https://github.com/simd-everywhere/simde) | in ARM builds of the Python engine (`engine/`) and in the browser demo (`web/`), not in the library | MIT, text below |
| C++ runtime | compiled into the Android build (LLVM libc++), and into programs built with `cmake/embedded-arm64.cmake` (GCC libstdc++) | Apache-2.0 with LLVM exception; GPL-3.0 with the GCC Runtime Library Exception. Both exceptions allow linking into any program |
| AdaLAM match filter | `core/core.cpp`, rewritten from the paper (Cavalli et al., ECCV 2020) and kornia's version | BSD-3-Clause (original repository, read on 2026-12-30), text below; kornia: Apache-2.0 |

NumPy (BSD-3-Clause) and pycolmap (BSD-3-Clause) are used by the Python parts and are not included.

## ALIKED (research weights of the Python engine only)

`engine/checkpoints/aliked_rot5.pt` and `engine/checkpoints/steerers/` are derived from the weights of [ALIKED](https://github.com/Shiaoming/ALIKED) (Zhao et al.), BSD 3-Clause. The DASH library and the `dashcv` package do not contain or use them.

Copyright (c) 2022, Zhao Xiaoming
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## AdaLAM

https://github.com/cavalli1234/AdaLAM

BSD 3-Clause License

Copyright (c) 2020, Luca Cavalli
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## SIMDe (ARM builds of the Python engine, and the browser demo)

https://github.com/simd-everywhere/simde

Copyright (c) 2017 Evan Nemerson <evan@nemerson.com>

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Copyright holders named in its x86 headers:
  2015      Brandon Rowlett <browlett@nvidia.com>
  2015      Ken Fast <kfast@gdeb.com>
  2015-2017 John W. Ratcliff <jratcliffscarab@gmail.com>
  2016      Thomas Pornin <pornin@bolet.org>
  2017      Evan Nemerson <evan@nemerson.com>
  2017      Hasindu Gamaarachchi <hasindu@unsw.edu.au>
  2017-2020 Evan Nemerson <evan@nemerson.com>
  2018      Jeff Daily <jeff.daily@amd.com>
  2018-2020 Evan Nemerson <evan@nemerson.com>
  2019      Evan Nemerson <evan@nemerson.com>
  2019-2020 Michael R. Crusoe <crusoe@debian.org>
  2020      Ashleigh Newman-Jones <ashnewman-jones@hotmail.co.uk>
  2020      Christopher Moore <moore@free.fr>
  2020      Evan Nemerson <evan@nemerson.com>
  2020      Hidayat Khan <huk2209@gmail.com>
  2020      Himanshi Mathur <himanshi18037@iiitd.ac.in>
  2020      kitegi <kitegi@users.noreply.github.com>
  2020 Michael R. Crusoe <crusoe@debian.org>
  2020-2021 Christopher Moore <moore@free.fr>
  2020-2021 Evan Nemerson <evan@nemerson.com>
  2020-2022 Evan Nemerson <evan@nemerson.com>
  2021      Andrew Rodriguez <anrodriguez@linkedin.com>
  2021      Christopher Moore <moore@free.fr>
  2021      Evan Nemerson <evan@nemerson.com>
  2021      Kunwar Maheep Singh <kunwar.maheep@students.iiit.ac.in>
  2022      Evan Nemerson <evan@nemerson.com>
  2022      Paul Saab <ps@mu.org>
  2023      Michael R. Crusoe <crusoe@debian.org>
  2023-2025 Michael R. Crusoe <crusoe@debian.org>
  2023-2026 Michael R. Crusoe <crusoe@debian.org>
  2024      Robin Christ <robinchrist@users.noreply.github.com>
  2025      Adrian Riedl <Adrian.Riedl@in.tum.de>
  2025      Michael R. Crusoe <crusoe@debian.org>
  2025      Mickey Zhu <mickey_zhu@realsil.com.cn>
  2025  Thomas Magnusson <herr.thomas.magnusson@gmail.com>
  2026      Michael R. Crusoe <crusoe@debian.org>
  2026      Thomas Magnusson <herr.thomas.magnusson@gmail.com>
