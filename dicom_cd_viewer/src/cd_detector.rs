//! Cross-platform optical CD/DVD and removable media detection.
//!
//! Runs all OS volume enumeration on a dedicated background thread inside [`CdWatcher`]
//! so the UI frame loop never stalls on slow or spinning-up optical drives.

use crate::domain::{MediaKind, VolumeSource};
use log::{debug, warn};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const POLL_INTERVAL: Duration = Duration::from_millis(1500);

#[cfg(target_os = "macos")]
const MACOS_SYSTEM_MOUNTS: &[&str] = &[
    "Macintosh HD",
    "Preboot",
    "Recovery",
    "VM",
    "Update",
    "Data",
];

#[cfg(target_os = "linux")]
const LINUX_ISO9660_MAGIC: u64 = 0x9660;
#[cfg(target_os = "linux")]
const LINUX_UDF_MAGIC: u64 = 0x1501_3346;

#[derive(Default)]
struct WatcherControl {
    stop: bool,
    refresh: bool,
}

/// Background watcher that periodically polls mounted optical/removable volumes
/// and wakes the UI thread whenever the detected set changes.
pub struct CdWatcher {
    volumes: Arc<Mutex<Vec<VolumeSource>>>,
    control: Arc<(Mutex<WatcherControl>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl CdWatcher {
    /// Starts the watcher thread with an immediate initial scan (non-blocking for caller).
    ///
    /// When `repaint_ctx` is provided, `request_repaint()` is invoked whenever the
    /// sorted list of detected volumes changes.
    pub fn start(repaint_ctx: Option<egui::Context>) -> Self {
        let volumes = Arc::new(Mutex::new(Vec::new()));
        let control = Arc::new((Mutex::new(WatcherControl::default()), Condvar::new()));

        let thread_volumes = Arc::clone(&volumes);
        let thread_control = Arc::clone(&control);

        let handle = thread::Builder::new()
            .name("cd-watcher".to_string())
            .spawn(move || {
                // Immediate initial scan on the background thread so UI never blocks on OS I/O.
                let mut last_snapshot = detect_volumes_once();
                let had_initial = !last_snapshot.is_empty();
                {
                    let mut guard = thread_volumes.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = last_snapshot.clone();
                }
                if had_initial {
                    if let Some(ctx) = &repaint_ctx {
                        ctx.request_repaint();
                    }
                }
                debug!("CdWatcher initial scan found {} volume(s)", last_snapshot.len());

                loop {
                    let (lock, cvar) = &*thread_control;
                    let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if !ctrl.stop && !ctrl.refresh {
                        let (next_ctrl, _) = cvar
                            .wait_timeout(ctrl, POLL_INTERVAL)
                            .unwrap_or_else(|e| e.into_inner());
                        ctrl = next_ctrl;
                    }
                    if ctrl.stop {
                        break;
                    }
                    ctrl.refresh = false;
                    drop(ctrl);

                    let current = detect_volumes_once();
                    if current != last_snapshot {
                        debug!(
                            "CdWatcher volume list changed: {} -> {} volume(s)",
                            last_snapshot.len(),
                            current.len()
                        );
                        last_snapshot = current.clone();
                        {
                            let mut guard =
                                thread_volumes.lock().unwrap_or_else(|e| e.into_inner());
                            *guard = current;
                        }
                        if let Some(ctx) = &repaint_ctx {
                            ctx.request_repaint();
                        }
                    }
                }
                debug!("CdWatcher background thread exiting cleanly");
            })
            .ok();

        if handle.is_none() {
            warn!("Failed to spawn cd-watcher background thread");
        }

        Self {
            volumes,
            control,
            handle,
        }
    }

    /// Returns a non-blocking snapshot of the currently detected volumes, sorted by priority.
    pub fn volumes(&self) -> Vec<VolumeSource> {
        self.volumes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Wakes the background polling thread immediately for a fresh scan.
    pub fn refresh_now(&self) {
        let (lock, cvar) = &*self.control;
        let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.refresh = true;
        cvar.notify_all();
    }
}

impl Drop for CdWatcher {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.control;
        {
            let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.stop = true;
        }
        cvar.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Performs a single synchronous scan for optical CD/DVD and removable volumes,
/// returning them sorted with optical+DICOMDIR sources first.
pub fn detect_volumes_once() -> Vec<VolumeSource> {
    #[cfg(target_os = "macos")]
    let mut volumes = detect_macos();

    #[cfg(target_os = "windows")]
    let mut volumes = detect_windows();

    #[cfg(target_os = "linux")]
    let mut volumes = detect_linux();

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    let mut volumes = Vec::new();

    sort_volumes(&mut volumes);
    volumes
}

/// Sorts volumes: OpticalCdDvd+DICOMDIR, OpticalCdDvd, Removable+DICOMDIR, Removable, then label.
fn sort_volumes(volumes: &mut [VolumeSource]) {
    volumes.sort_by(|a, b| {
        volume_sort_rank(a)
            .cmp(&volume_sort_rank(b))
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
            .then_with(|| a.mount_path.cmp(&b.mount_path))
    });
}

fn volume_sort_rank(volume: &VolumeSource) -> u8 {
    match (volume.kind, volume.has_dicomdir) {
        (MediaKind::OpticalCdDvd, true) => 0,
        (MediaKind::OpticalCdDvd, false) => 1,
        (MediaKind::Removable, true) => 2,
        (MediaKind::Removable, false) => 3,
        (MediaKind::LocalDirectory, true) => 4,
        (MediaKind::LocalDirectory, false) => 5,
    }
}

/// Classifies a user-selected directory based on its underlying filesystem/drive type.
pub fn classify_directory(path: &Path) -> MediaKind {
    #[cfg(target_os = "macos")]
    {
        return classify_macos(path);
    }

    #[cfg(target_os = "linux")]
    {
        return classify_linux(path);
    }

    #[cfg(target_os = "windows")]
    {
        return classify_windows(path);
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = path;
        MediaKind::LocalDirectory
    }
}

/// Searches for `DICOMDIR` (case-insensitive) in `root`, and if absent checks one level
/// deep for `DICOM/DICOMDIR` (also case-insensitive).
pub fn find_dicomdir_in_root(root: &Path) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }

    if let Some(found) = find_child_case_insensitive(root, "dicomdir", false) {
        return Some(found);
    }

    let dicom_subdir = find_child_case_insensitive(root, "dicom", true)?;
    find_child_case_insensitive(&dicom_subdir, "dicomdir", false)
}

fn find_child_case_insensitive(dir: &Path, target_lower: &str, want_dir: bool) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().to_ascii_lowercase() != target_lower {
            continue;
        }
        let path = entry.path();
        let matches_type = if want_dir {
            path.is_dir()
        } else {
            path.is_file()
        };
        if matches_type {
            return Some(path);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// macOS implementation
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
fn statfs_macos(path: &Path) -> Option<(String, String)> {
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }

    let fstype = unsafe { CStr::from_ptr(stat.f_fstypename.as_ptr()) }
        .to_string_lossy()
        .to_ascii_lowercase();
    let mount_on = unsafe { CStr::from_ptr(stat.f_mntonname.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Some((fstype, mount_on))
}

#[cfg(target_os = "macos")]
fn is_macos_optical_fstype(fstype: &str) -> bool {
    matches!(fstype, "cd9660" | "udf")
}

#[cfg(target_os = "macos")]
fn detect_macos() -> Vec<VolumeSource> {
    let mut volumes = Vec::new();
    let entries = match std::fs::read_dir("/Volumes") {
        Ok(entries) => entries,
        Err(err) => {
            warn!("Failed to read /Volumes: {err}");
            return volumes;
        }
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }

        let name = entry.file_name().to_string_lossy().into_owned();
        if MACOS_SYSTEM_MOUNTS.iter().any(|sys| sys.eq_ignore_ascii_case(&name)) {
            continue;
        }

        // Skip symlinks or entries resolving to the root filesystem.
        if let Ok(canonical) = std::fs::canonicalize(&path) {
            if canonical == Path::new("/") {
                continue;
            }
        }

        let kind = match statfs_macos(&path) {
            Some((fstype, mount_on)) => {
                if mount_on == "/" {
                    continue;
                }
                if is_macos_optical_fstype(&fstype) {
                    MediaKind::OpticalCdDvd
                } else {
                    MediaKind::Removable
                }
            }
            None => MediaKind::Removable,
        };

        let has_dicomdir = find_dicomdir_in_root(&path).is_some();
        if is_app_installer_volume(&path, kind, has_dicomdir) {
            debug!("Skipping mounted app installer volume: {}", path.display());
            continue;
        }
        volumes.push(VolumeSource {
            mount_path: path,
            label: name,
            kind,
            has_dicomdir,
        });
    }

    volumes
}

#[cfg(any(target_os = "macos", test))]
fn is_app_installer_volume(path: &Path, kind: MediaKind, has_dicomdir: bool) -> bool {
    if kind.is_optical() || has_dicomdir {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        name.to_string_lossy().to_ascii_lowercase().ends_with(".app")
            && entry.path().is_dir()
    })
}

#[cfg(target_os = "macos")]
fn classify_macos(path: &Path) -> MediaKind {
    if let Some((fstype, mount_on)) = statfs_macos(path) {
        if is_macos_optical_fstype(&fstype) {
            return MediaKind::OpticalCdDvd;
        }
        if mount_on != "/" && mount_on.starts_with("/Volumes/") {
            return MediaKind::Removable;
        }
    }
    MediaKind::LocalDirectory
}

// ---------------------------------------------------------------------------
// Linux implementation
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn statfs_linux_magic(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    Some(stat.f_type as u64)
}

#[cfg(target_os = "linux")]
fn is_linux_optical_magic(magic: u64) -> bool {
    magic == LINUX_ISO9660_MAGIC || magic == LINUX_UDF_MAGIC
}

#[cfg(target_os = "linux")]
fn detect_linux() -> Vec<VolumeSource> {
    use std::os::unix::fs::MetadataExt;

    let mut volumes = Vec::new();
    let bases = ["/media", "/run/media", "/mnt"];

    for base in bases {
        let base_path = Path::new(base);
        let base_dev = std::fs::metadata(base_path).ok().map(|m| m.dev());
        let entries = match std::fs::read_dir(base_path) {
            Ok(entries) => entries,
            Err(_) => continue,
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }

            let entry_dev = std::fs::metadata(&path).ok().map(|m| m.dev());
            let is_mountpoint = match (base_dev, entry_dev) {
                (Some(parent), Some(child)) => parent != child,
                _ => false,
            };

            // On systemd/modern distros, /run/media/<user>/<volume> nests one level below base.
            if !is_mountpoint && matches!(base, "/run/media" | "/media") {
                if let Ok(subentries) = std::fs::read_dir(&path) {
                    for sub in subentries.flatten() {
                        let sub_path = sub.path();
                        if !sub_path.is_dir() {
                            continue;
                        }
                        let sub_label = sub.file_name().to_string_lossy().into_owned();
                        volumes.push(build_linux_volume(sub_path, sub_label));
                    }
                    continue;
                }
            }

            let label = entry.file_name().to_string_lossy().into_owned();
            volumes.push(build_linux_volume(path, label));
        }
    }

    volumes
}

#[cfg(target_os = "linux")]
fn build_linux_volume(path: PathBuf, label: String) -> VolumeSource {
    let kind = match statfs_linux_magic(&path) {
        Some(magic) if is_linux_optical_magic(magic) => MediaKind::OpticalCdDvd,
        _ => MediaKind::Removable,
    };
    let has_dicomdir = find_dicomdir_in_root(&path).is_some();
    VolumeSource {
        mount_path: path,
        label,
        kind,
        has_dicomdir,
    }
}

#[cfg(target_os = "linux")]
fn classify_linux(path: &Path) -> MediaKind {
    if let Some(magic) = statfs_linux_magic(path) {
        if is_linux_optical_magic(magic) {
            return MediaKind::OpticalCdDvd;
        }
    }
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if ["/media", "/run/media", "/mnt"]
        .iter()
        .any(|prefix| canonical.starts_with(prefix))
    {
        return MediaKind::Removable;
    }
    MediaKind::LocalDirectory
}

// ---------------------------------------------------------------------------
// Windows implementation
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
const DRIVE_REMOVABLE: u32 = 2;
#[cfg(target_os = "windows")]
const DRIVE_CDROM: u32 = 5;

#[cfg(target_os = "windows")]
struct ErrorModeGuard(u32);

#[cfg(target_os = "windows")]
impl ErrorModeGuard {
    fn suppress_media_dialogs() -> Self {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOOPENFILEERRORBOX,
        };
        let prev = unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX) };
        Self(prev)
    }
}

#[cfg(target_os = "windows")]
impl Drop for ErrorModeGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Diagnostics::Debug::SetErrorMode;
        unsafe {
            SetErrorMode(self.0);
        }
    }
}

#[cfg(target_os = "windows")]
fn to_wide_null(s: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

#[cfg(target_os = "windows")]
fn detect_windows() -> Vec<VolumeSource> {
    use windows_sys::Win32::Storage::FileSystem::{
        GetDriveTypeW, GetLogicalDrives, GetVolumeInformationW,
    };

    let _guard = ErrorModeGuard::suppress_media_dialogs();
    let drives = unsafe { GetLogicalDrives() };
    let mut volumes = Vec::new();

    for i in 0..26u32 {
        if drives & (1 << i) == 0 {
            continue;
        }
        let letter = (b'A' + i as u8) as char;
        let root_str = format!("{letter}:\\");
        let wide_root = to_wide_null(&root_str);

        let drive_type = unsafe { GetDriveTypeW(wide_root.as_ptr()) };
        let kind = match drive_type {
            DRIVE_CDROM => MediaKind::OpticalCdDvd,
            DRIVE_REMOVABLE => MediaKind::Removable,
            _ => continue,
        };

        let mut volume_name_buf = [0u16; 261];
        let mut serial_number = 0u32;
        let mut max_component_len = 0u32;
        let mut fs_flags = 0u32;

        let ok = unsafe {
            GetVolumeInformationW(
                wide_root.as_ptr(),
                volume_name_buf.as_mut_ptr(),
                volume_name_buf.len() as u32,
                &mut serial_number,
                &mut max_component_len,
                &mut fs_flags,
                std::ptr::null_mut(),
                0,
            )
        };

        let mount_path = PathBuf::from(&root_str);
        let (label, has_dicomdir) = if ok != 0 {
            let end = volume_name_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(volume_name_buf.len());
            let raw_name = String::from_utf16_lossy(&volume_name_buf[..end])
                .trim()
                .to_string();
            let label = if raw_name.is_empty() {
                default_windows_label(kind, letter)
            } else {
                raw_name
            };
            let has_dicomdir = find_dicomdir_in_root(&mount_path).is_some();
            (label, has_dicomdir)
        } else {
            (default_windows_label(kind, letter), false)
        };

        volumes.push(VolumeSource {
            mount_path,
            label,
            kind,
            has_dicomdir,
        });
    }

    volumes
}

#[cfg(target_os = "windows")]
fn default_windows_label(kind: MediaKind, letter: char) -> String {
    match kind {
        MediaKind::OpticalCdDvd => format!("CD-ROM ({letter}:)"),
        MediaKind::Removable => format!("Removable ({letter}:)"),
        MediaKind::LocalDirectory => format!("Drive ({letter}:)"),
    }
}

#[cfg(target_os = "windows")]
fn classify_windows(path: &Path) -> MediaKind {
    use std::path::Component;
    use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;

    let mut root_str = String::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => {
                root_str.push_str(&prefix.as_os_str().to_string_lossy());
            }
            Component::RootDir => {
                root_str.push('\\');
                break;
            }
            _ => break,
        }
    }

    if root_str.is_empty() {
        return MediaKind::LocalDirectory;
    }

    let _guard = ErrorModeGuard::suppress_media_dialogs();
    let wide_root = to_wide_null(&root_str);
    match unsafe { GetDriveTypeW(wide_root.as_ptr()) } {
        DRIVE_CDROM => MediaKind::OpticalCdDvd,
        DRIVE_REMOVABLE => MediaKind::Removable,
        _ => MediaKind::LocalDirectory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_sorting_orders_optical_and_dicomdir_first() {
        let mut volumes = vec![
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/USB_B"),
                label: "Zebra USB".to_string(),
                kind: MediaKind::Removable,
                has_dicomdir: false,
            },
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/USB_A"),
                label: "Alpha USB".to_string(),
                kind: MediaKind::Removable,
                has_dicomdir: true,
            },
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/CD_NO_DIR"),
                label: "Backup CD".to_string(),
                kind: MediaKind::OpticalCdDvd,
                has_dicomdir: false,
            },
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/CD_STUDY_B"),
                label: "Study B".to_string(),
                kind: MediaKind::OpticalCdDvd,
                has_dicomdir: true,
            },
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/CD_STUDY_A"),
                label: "study a".to_string(),
                kind: MediaKind::OpticalCdDvd,
                has_dicomdir: true,
            },
            VolumeSource {
                mount_path: PathBuf::from("/Volumes/USB_C"),
                label: "Beta USB".to_string(),
                kind: MediaKind::Removable,
                has_dicomdir: false,
            },
        ];

        sort_volumes(&mut volumes);

        let labels: Vec<&str> = volumes.iter().map(|v| v.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "study a",
                "Study B",
                "Backup CD",
                "Alpha USB",
                "Beta USB",
                "Zebra USB",
            ]
        );
    }

    #[test]
    fn find_dicomdir_case_insensitive_root_and_subdir() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(find_dicomdir_in_root(tmp.path()).is_none());

        // Nested case-insensitive DICOM/DICOMDIR fallback.
        let nested_dir = tmp.path().join("DiCoM");
        std::fs::create_dir_all(&nested_dir).unwrap();
        let nested_file = nested_dir.join("dicomdir");
        std::fs::write(&nested_file, b"stub").unwrap();
        assert_eq!(
            find_dicomdir_in_root(tmp.path()).as_deref(),
            Some(nested_file.as_path())
        );

        // Root-level DICOMDIR takes priority over nested DICOM/DICOMDIR.
        let root_file = tmp.path().join("DicomDir");
        std::fs::write(&root_file, b"stub").unwrap();
        assert_eq!(
            find_dicomdir_in_root(tmp.path()).as_deref(),
            Some(root_file.as_path())
        );
    }

    #[test]
    fn find_dicomdir_missing_or_non_dir_returns_none() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("not_a_dir");
        std::fs::write(&file, b"data").unwrap();
        assert!(find_dicomdir_in_root(&file).is_none());
        assert!(find_dicomdir_in_root(&tmp.path().join("missing")).is_none());
    }

    #[test]
    fn classify_directory_on_tempdir_is_local() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(classify_directory(tmp.path()), MediaKind::LocalDirectory);
    }

    #[test]
    fn cd_watcher_starts_and_drops_cleanly() {
        let watcher = CdWatcher::start(None);
        watcher.refresh_now();
        let _snapshot = watcher.volumes();
        drop(watcher);
    }

    #[test]
    fn skips_macos_app_installer_dmg_without_dicomdir() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("OpenCode.app")).unwrap();

        assert!(is_app_installer_volume(
            tmp.path(),
            MediaKind::Removable,
            false
        ));
        assert!(!is_app_installer_volume(
            tmp.path(),
            MediaKind::OpticalCdDvd,
            false
        ));
        assert!(!is_app_installer_volume(
            tmp.path(),
            MediaKind::Removable,
            true
        ));
    }
}
