# Third-Party Open-Source Notices

SpeedyPACS is built with open-source Rust crates and embedded assets. The following notices are provided in compliance with the redistribution requirements of their respective licenses, verified against `dicom_cd_viewer/Cargo.lock` for SpeedyPACS **v1.0.0**.

---

## Summary of Direct & Key Bundled Dependencies

| Component | Version | Author / Maintainer | License | Repository |
| :--- | :--- | :--- | :--- | :--- |
| `dicom-core` | `0.10.1` | Eduardo Pinho (Enet4) & dicom-rs contributors | `MIT OR Apache-2.0` | <https://github.com/Enet4/dicom-rs> |
| `dicom-dictionary-std` | `0.10.1` | Eduardo Pinho (Enet4) & dicom-rs contributors | `MIT OR Apache-2.0` | <https://github.com/Enet4/dicom-rs> |
| `dicom-object` | `0.10.1` | Eduardo Pinho (Enet4) & dicom-rs contributors | `MIT OR Apache-2.0` | <https://github.com/Enet4/dicom-rs> |
| `dicom-pixeldata` | `0.10.1` | Eduardo Pinho (Enet4) & dicom-rs contributors | `MIT OR Apache-2.0` | <https://github.com/Enet4/dicom-rs> |
| `egui` | `0.29.1` | Emil Ernerfeldt & egui contributors | `MIT OR Apache-2.0` | <https://github.com/emilk/egui> |
| `eframe` | `0.29.1` | Emil Ernerfeldt & egui contributors | `MIT OR Apache-2.0` | <https://github.com/emilk/egui> |
| `egui-wgpu` | `0.29.1` | Emil Ernerfeldt & egui contributors | `MIT OR Apache-2.0` | <https://github.com/emilk/egui> |
| `epaint_default_fonts` | `0.29.1` | Emil Ernerfeldt & upstream font authors | `(MIT OR Apache-2.0) AND OFL-1.1 AND LicenseRef-UFL-1.0` | <https://github.com/emilk/egui> |
| `wgpu` | `22.1.0` | The gfx-rs developers | `MIT OR Apache-2.0` | <https://github.com/gfx-rs/wgpu> |
| `openjp2` | `0.6.1` | Neopallium / UCL OpenJPEG contributors | `BSD-2-Clause` | <https://github.com/Neopallium/openjp2> |
| `jpeg-encoder` | `0.7.1` | Volker Ströbel & IJG contributors | `(MIT OR Apache-2.0) AND IJG` | <https://github.com/vstroebel/jpeg-encoder> |
| `image` | `0.25.10` | image-rs contributors | `MIT OR Apache-2.0` | <https://github.com/image-rs/image> |
| `rayon` | `1.12.0` | rayon-rs contributors | `MIT OR Apache-2.0` | <https://github.com/rayon-rs/rayon> |
| `crossbeam-channel` | `0.5.17` | crossbeam-rs contributors | `MIT OR Apache-2.0` | <https://github.com/crossbeam-rs/crossbeam> |
| `rfd` | `0.15.4` | PolyMeilex & contributors | `MIT` | <https://github.com/PolyMeilex/rfd> |
| `walkdir` | `2.5.1` | Andrew Gallant (BurntSushi) | `Unlicense OR MIT` | <https://github.com/BurntSushi/walkdir> |
| `bytemuck` | `1.25.2` | Lokathor & contributors | `Zlib OR Apache-2.0 OR MIT` | <https://github.com/Lokathor/bytemuck> |
| `anyhow` | `1.0.105` | David Tolnay | `MIT OR Apache-2.0` | <https://github.com/dtolnay/anyhow> |
| `log` | `0.4.35` | The Rust Project Developers | `MIT OR Apache-2.0` | <https://github.com/rust-lang/log> |
| `env_logger` | `0.11.13` | The Rust Project Developers | `MIT OR Apache-2.0` | <https://github.com/rust-cli/env_logger> |
| `libc` | `0.2.192` | The Rust Project Developers | `MIT OR Apache-2.0` | <https://github.com/rust-lang/libc> |
| `windows-sys` | `0.59.0` (also transitive `0.52.0`, `0.61.2`, `0.101.0`) | Microsoft Corporation | `MIT OR Apache-2.0` | <https://github.com/microsoft/windows-rs> |
| `winresource` | `0.1.34` | Benjamin Rische & contributors | `MIT` | <https://github.com/BenjaminRi/winresource> |
| `tempfile` *(dev-only)* | `3.27.0` | Steven Allen & contributors | `MIT OR Apache-2.0` | <https://github.com/Stebalien/tempfile> |

Full texts of the MIT and Apache-2.0 licenses are provided in [`LICENSE`](./LICENSE). Specific binary-redistribution notices required by non-MIT/Apache components appear below.

---

## `openjp2` (`0.6.1`) — BSD 2-Clause License

```text
Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium
Copyright (c) 2002-2014, Professor Benoit Macq
Copyright (c) 2003-2014, Antonin Descampe
Copyright (c) 2003-2009, Francois-Olivier Devaux
Copyright (c) 2005, Herve Drolon, FreeImage Team
Copyright (c) 2002-2003, Yannick Verschueren
Copyright (c) 2001-2003, David Janssens
Copyright (c) 2011-2012, Centre National d'Etudes Spatiales (CNES), France
Copyright (c) 2012, CS Systemes d'Information, France

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## `jpeg-encoder` (`0.7.1`) — Independent JPEG Group (IJG) Notice

This software is based in part on the work of the Independent JPEG Group.

The `jpeg-encoder` crate is dual-licensed under `MIT OR Apache-2.0`, with FDCT portions derived from `mozjpeg` / the Independent JPEG Group's software under the IJG terms:

```text
This software is copyright (C) 1991-2020, Thomas G. Lane, Guido Vollbeding.
All Rights Reserved except as specified below.

Permission is hereby granted to use, copy, modify, and distribute this
software (or portions thereof) for any purpose, without fee, subject to these
conditions:
(1) If any part of the source code for this software is distributed, then this
README file must be included, with this copyright and no-warranty notice
unaltered; and any additions, deletions, or changes to the original files
must be clearly indicated in accompanying documentation.
(2) If only executable code is distributed, then the accompanying
documentation must state that "this software is based in part on the work of
the Independent JPEG Group".
(3) Permission for use of this software is granted only if the user accepts
full responsibility for any undesirable consequences; the authors accept
NO LIABILITY for damages of any kind.
```

---

## `epaint_default_fonts` (`0.29.1`) — Embedded Font Licenses

SpeedyPACS bundles the default fonts provided by `egui` / `epaint_default_fonts`:

1. **`Ubuntu-Light.ttf`** — **Ubuntu Font Licence Version 1.0** (`UFL-1.0`)
   - Copyright (c) Canonical Ltd.
   - Licensed under the Ubuntu Font Licence 1.0: fonts may be used, studied, modified, bundled, embedded, and redistributed freely under the terms of the UFL (<https://ubuntu.com/legal/font-licence>).
2. **`Hack-Regular.ttf`** — **MIT License** / **Bitstream Vera License** (Hack Project)
   - Copyright (c) 2018 Source Foundry Authors (MIT License).
   - Incorporates work from the DejaVu project (public domain) and Bitstream Vera Sans Mono (Copyright 2003 Bitstream, Inc., licensed under the Bitstream Vera License with Reserved Font Names "Bitstream" and "Vera").
3. **`NotoEmoji-Regular.ttf`** — **SIL Open Font License, Version 1.1** (`OFL-1.1`)
   - Licensed under the SIL Open Font License 1.1 (<http://scripts.sil.org/OFL>).
4. **`emoji-icon-font.ttf`** — **MIT License**
   - Copyright (c) 2014 John Slegers.

---

## `dicom-rs`, `egui`, and `wgpu`

- **`dicom-rs`** (`dicom-core`, `dicom-dictionary-std`, `dicom-object`, `dicom-pixeldata` `0.10.1`) — Copyright (c) Eduardo Pinho (Enet4) and contributors (`MIT OR Apache-2.0`).
- **`egui` / `eframe` / `egui-wgpu`** (`0.29.1`) — Copyright (c) Emil Ernerfeldt and contributors (`MIT OR Apache-2.0`).
- **`wgpu`** (`22.1.0`) — Copyright (c) 2021 The gfx-rs developers (`MIT OR Apache-2.0`).
