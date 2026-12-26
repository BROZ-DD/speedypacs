<div align="center">

<img src="dicom_cd_viewer/assets/icon_256.png" alt="SpeedyPACS Logo" width="128" height="128" />

# SpeedyPACS

**Visualizzatore DICOM nativo ultra-veloce in Rust per macOS e Windows — con ricostruzione MPR 3 piani e zero thrashing della testina ottica.**

[![Release](https://img.shields.io/github/v/release/BROZ-DD/speedypacs?style=flat-square&color=2563EB&label=Release)](https://github.com/BROZ-DD/speedypacs/releases/latest)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-10B981?style=flat-square)](./LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/BROZ-DD/speedypacs/ci.yml?style=flat-square&label=CI)](https://github.com/BROZ-DD/speedypacs/actions/workflows/ci.yml)

<br />

<a href="https://github.com/BROZ-DD/speedypacs/releases/latest/download/SpeedyPACS-macOS-arm64.zip">
  <img src="https://img.shields.io/badge/Download-macOS%20(Apple%20Silicon)-111827?style=for-the-badge&logo=apple&logoColor=white" alt="Download SpeedyPACS per macOS" />
</a>
&nbsp;
<a href="https://github.com/BROZ-DD/speedypacs/releases/latest/download/SpeedyPACS-Windows-x64.exe">
  <img src="https://img.shields.io/badge/Download-Windows%20(x64%20Standalone)-2563EB?style=for-the-badge&logo=windows&logoColor=white" alt="Download SpeedyPACS per Windows" />
</a>

<br />

<sub>100% offline · Zero telemetria · Zero installazione complessa · <a href="./SECURITY.md">Sicurezza e verifica SHA-256</a> · <a href="./CHANGELOG.md">Changelog</a> · <a href="https://www.radiodictate.uk">RadioDictate</a></sub>

</div>

---

> **Avviso Clinico / Disclaimer (Non-Medical Device)**
>
> SpeedyPACS è un software open-source destinato esclusivamente alla **consultazione personale, didattica e di ricerca**. **Non è un dispositivo medico certificato** (privo di marcatura CE / autorizzazione FDA) e **non deve essere utilizzato per diagnosi cliniche primarie** o decisioni terapeutiche.

---

## Funzionalità principali

- **Rilevamento istantaneo CD/DVD & indicizzazione `< 50 ms`**: watcher OS-native (`statfs` su macOS/Unix, Win32 su Windows) con fast-path `DICOMDIR` case-insensitive.
- **Fallback header-only resiliente**: scansiona alberi ISO-9660 senza estensione fermandosi prima di `PixelData`, gestendo sequenze `SQ` a lunghezza indefinita (`0xFFFF_FFFF`) e ordinamento spaziale via proiezione **IPP / IOP** quando `SliceLocation` è assente.
- **Anteprime centrali nel Launcher**: genera in background miniature rappresentative a metà serie direttamente nel selettore iniziale prima del caricamento completo (2 anteprime su supporti ottici, 3 su cartelle locali).
- **Scheduler ottico preemptive + cache RAM LRU (1.5 GiB)**: lettura strettamente sequenziale su CD/DVD (zero head-seek thrashing), parallela su SSD/NVMe, decode CPU sovrapposto con `rayon` e pre-emption immediata al cambio serie.
- **Decode zero-copy pure-Rust con supporto `HighBit`**: percorso rapido per immagini monocromatiche non compresse con shift `HighBit` non standard + codec JPEG, JPEG 2000 (`openjp2`), RLE e Deflate via `dicom-pixeldata`.
- **Ricostruzione MPR 3D (`M`)**: volume `f32` contiguo pure-Rust con viste ortogonali **Assiale**, **Coronale** e **Sagittale**, crosshair sincronizzati a colori (blu/smeraldo/ambra) e spacing voxel fisico (`PixelSpacing` + delta Z mediano).
- **Viewport GPU `wgpu` (`R32Float`)**: layout `1×1`, `1×2`, `2×2` e `MPR` con scorrimento sincronizzabile, preset CT (`1`–`5`), **slider W/L dinamici** nel popover `WL/WW` (tarati automaticamente per TC e RM), inversione scala di grigi (`I`) e fallback CPU.
- **Screenshot solo-viewport**: esporta in PNG esclusivamente l'area diagnostica destra (senza barra strumenti o sidebar) tramite finestra di salvataggio nativa.

## Benchmark verificati (release build)

Dataset sintetico ospedaliero da **72 slice (`24.82 MB` su disco → `49.5 MB` `f32` decodificati in RAM)** — TC Scout, TC Torace 40 slice, RM Encefalo 30 slice:

| Metrica | Risultato |
| :--- | :--- |
| Indicizzazione `DICOMDIR` fast-path | **1.09 ms** |
| Header-only fallback scan | **1.04 ms** (SSD parallelo) · **1.88 ms** (CD sequenziale) |
| Latenza prima slice decodificata | **1.39 ms** (SSD parallelo) · **2.95 ms** (CD sequenziale + Rayon) |
| Throughput pipeline completa (72 slice) | **1,732.2 MB/s** (SSD) · **1,103.0 MB/s** (CD seq) |

> Il decode pure-Rust risulta **>300× più veloce di un lettore CD 24× (~3.6 MB/s)**, nascondendo completamente il costo CPU dietro l'I/O ottico.

---

## Primo avvio (binari community senza firma a pagamento)

I file nella sezione [Releases](https://github.com/BROZ-DD/speedypacs/releases/latest) sono accompagnati da `SHA256SUMS.txt` per la verifica di integrità.

### macOS (Apple Silicon)
1. Scarica ed estrai [`SpeedyPACS-macOS-arm64.zip`](https://github.com/BROZ-DD/speedypacs/releases/latest/download/SpeedyPACS-macOS-arm64.zip).
2. Sposta `SpeedyPACS.app` in `/Applications/`.
3. Al primo avvio fai **Tasto destro (o Control-click) → Apri** e conferma **Apri**.
4. In alternativa, da Terminale:
   ```bash
   xattr -dr com.apple.quarantine /Applications/SpeedyPACS.app
   ```

### Windows (x86_64)
1. Scarica [`SpeedyPACS-Windows-x64.exe`](https://github.com/BROZ-DD/speedypacs/releases/latest/download/SpeedyPACS-Windows-x64.exe) (eseguibile standalone, nessuna installazione o DLL richiesta).
2. Se compare Microsoft Defender SmartScreen (*"PC protetto da Windows"*), clicca **Ulteriori informazioni → Esegui comunque**.

Maggiori dettagli e verifica checksum in [`SECURITY.md`](./SECURITY.md).

---

## Controlli e scorciatoie da tastiera

| Azione | Mouse / Trackpad | Tastiera |
| :--- | :--- | :--- |
| **Scorri slice** | Rotella mouse / scroll trackpad / barra verticale destra | `↑` / `→` (avanti), `↓` / `←` (indietro), `Home` / `End` |
| **Window / Level (contrasto)** | Trascina tasto sinistro (modalità `W/L`) o tasto destro | — |
| **Pan (sposta immagine)** | Tasto centrale, `Shift` + tasto sinistro, o modalità `Sposta` | — |
| **Zoom** | `Ctrl` / `Cmd` + rotella, o modalità `Zoom` + trascina verticale | — |
| **Preset CT (HU)** | Pillole nella barra superiore / popover `WL/WW` | `1`–`5` (Polmone, Tessuti Molli, Osso, Encefalo, Fegato) |
| **Auto W/L (default DICOM)** | Pulsante `Auto [0]` nel popover `WL/WW` | `0` |
| **Attiva / disattiva MPR 3 piani** | Pulsante layout `MPR` | `M` |
| **Inverti scala di grigi** | Pulsante `Inverti` | `I` |
| **Reset vista (W/L + Zoom/Pan)** | Pulsante `↺` | `R` |
| **Mostra/nascondi pannello serie** | Pulsante `‹` / `›` sulla sidebar | `B` |
| **Chiudi popover / Torna al Launcher** | Pulsante `←` | `Esc` |

---

## Architettura

Documentazione approfondita: [`dicom_cd_viewer/ARCHITECTURE.md`](./dicom_cd_viewer/ARCHITECTURE.md) · [`dicom_cd_viewer/GLOSSARY.md`](./dicom_cd_viewer/GLOSSARY.md)

```text
dicom_cd_viewer/src/
├── main.rs          # Entry point eframe/wgpu, icona finestra, CLI path opzionale
├── domain.rs        # Tipi di dominio puri (zero I/O, zero UI/GPU) e preset CT
├── cd_detector.rs   # Watcher OS-native non-bloccante (macOS statfs / Win32 / Linux)
├── dicom_index.rs   # Fast-path DICOMDIR (<50 ms) + fallback header-only con SQ/IPP/IOP
├── dicom_decode.rs  # Decoder pixel pure-Rust zero-copy + HighBit (uncompressed, JPEG, RLE, J2K)
├── cache.rs         # Cache RAM thread-safe LRU limitata in byte (default 1.5 GiB)
├── io_scheduler.rs  # Scheduler prioritario preemptive: 1 thread seq su CD / parallelo su SSD + rayon
├── mpr.rs           # Ricostruzione volumetrica MPR 3 piani (Assiale, Coronale, Sagittale)
├── renderer.rs      # Viewport GPU wgpu R32Float multi-slot + fallback CPU
└── app.rs           # UI SpeedyPACS (Launcher preview + Workspace 1×1/1×2/2×2/MPR + screenshot)
```

---

## Compilazione e benchmark da sorgente

```bash
cd dicom_cd_viewer

# Test completi (unit + integrazione E2E, warning come errori)
RUSTFLAGS="-D warnings" cargo test --all-targets

# Build release macOS (target nativo)
RUSTFLAGS="-D warnings" cargo build --release

# Cross-compile release Windows x86_64 (richiede mingw-w64)
RUSTFLAGS="-D warnings" cargo build --release --target x86_64-pc-windows-gnu

# Benchmark sintetico 72 slice (DICOMDIR + fallback + pipeline decode)
cargo run --release --example generate_demo_cd -- /tmp/speedypacs_demo_cd --bench

# Benchmark esteso 300 slice (~138 MB)
cargo run --release --example perf_bench -- --generate /tmp/speedypacs_bench_300
cargo run --release --example perf_bench -- --run-one /tmp/speedypacs_bench_300
```

---

## Licenza e attribuzioni

SpeedyPACS è rilasciato con doppia licenza **[MIT OR Apache-2.0](./LICENSE)** (`Copyright (c) 2026 SpeedyPACS Contributors`).

I componenti open-source di terze parti — inclusi **`dicom-rs`**, **`egui` / `eframe` / `egui-wgpu`**, **`wgpu`**, **`openjp2`** (BSD-2-Clause), **`jpeg-encoder`** (MIT/Apache-2.0 AND IJG) e i font di **`epaint_default_fonts`** (Ubuntu Font License 1.0, SIL Open Font License 1.1, Bitstream Vera/MIT) — sono attribuiti integralmente in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
