fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico")
            .set("ProductName", "SpeedyPACS")
            .set("FileDescription", "SpeedyPACS - Fast DICOM CD/DVD Viewer")
            .set("OriginalFilename", "SpeedyPACS.exe");

        if cfg!(not(windows))
            && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
        {
            let arch = std::env::var("CARGO_CFG_TARGET_ARCH")
                .unwrap_or_else(|_| "x86_64".to_string());
            let prefix = format!("{arch}-w64-mingw32");
            res.set_windres_path(&format!("{prefix}-windres"))
                .set_ar_path(&format!("{prefix}-ar"));
        }

        if let Err(err) = res.compile() {
            panic!("failed to compile Windows icon/version resource: {err}");
        }
    }
}
