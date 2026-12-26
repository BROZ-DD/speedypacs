# Security & Privacy

SpeedyPACS is designed from the ground up as a **100% offline, local-only** DICOM viewer.

## Offline Architecture & Zero Telemetry

- **Zero network calls**: SpeedyPACS contains no HTTP clients, sockets, analytics, crash reporters, auto-updaters, or telemetry endpoints. All source files in `dicom_cd_viewer/src/` operate exclusively on local files and GPU memory.
- **No cloud processing**: Patient studies and DICOM metadata never leave your computer.
- **No background services or daemons**: Everything runs inside the single desktop process and stops immediately when you close the window.

## Operating System Permissions

- **Optical CD/DVD & Removable Media**: Read-only access to detect mounted optical volumes and read `DICOMDIR` / DICOM study files. SpeedyPACS never writes to or modifies optical media or source DICOM folders.
- **User-Selected Local Folders**: Read-only access strictly to folders you explicitly open via the native file picker (`rfd`), drag-and-drop, or command-line argument.
- **Screenshot Export**: Writes a PNG file only when you explicitly trigger a screenshot and confirm the destination in the OS save dialog.

## Verifying Downloads (SHA-256)

Every GitHub Release includes a `SHA256SUMS.txt` file generated at build time. Compare your downloaded artifact against the published digest:

**macOS (Terminal):**
```bash
shasum -a 256 SpeedyPACS-macOS-arm64.zip
```

**Windows (PowerShell):**
```powershell
Get-FileHash .\SpeedyPACS-Windows-x64.exe -Algorithm SHA256
```

## First-Launch OS Warnings (Unsigned Community Binaries)

SpeedyPACS v1.0.0 release binaries are distributed without a paid Apple Developer ID notarization certificate or Windows EV code-signing certificate. The macOS bundle is ad-hoc signed (`codesign --force --deep --sign -`).

### macOS Gatekeeper
1. Unzip `SpeedyPACS-macOS-arm64.zip` and move `SpeedyPACS.app` to `/Applications/`.
2. On first launch, **Right-Click (or Control-Click) → Open**, then confirm **Open** in the dialog.
3. Alternatively, remove the download quarantine flag from Terminal:
   ```bash
   xattr -dr com.apple.quarantine /Applications/SpeedyPACS.app
   ```

### Windows SmartScreen
1. Run `SpeedyPACS-Windows-x64.exe`.
2. If Microsoft Defender SmartScreen displays *"PC protetto da Windows"*: click **Ulteriori informazioni** (*More info*), then **Esegui comunque** (*Run anyway*).

## Reporting a Vulnerability

If you discover a security issue (for example, a malformed DICOM file causing a crash or out-of-bounds read), please open a private security advisory on GitHub at `https://github.com/BROZ-DD/speedypacs/security/advisories/new` or an issue without uploading real patient-identifiable data (PHI).
