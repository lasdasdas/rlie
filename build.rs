use std::path::PathBuf;
use std::process::Command;

fn pkg_config_output(args: &[&str]) -> Option<String> {
    for name in ["opencv4", "opencv", "opencv5"] {
        let mut a = vec![name];
        a.extend_from_slice(args);
        if let Ok(o) = Command::new("pkg-config").args(&a).output()
            && o.status.success()
        {
            return Some(String::from_utf8_lossy(&o.stdout).to_string());
        }
    }
    None
}

fn opencv_version() -> String {
    if let Some(v) = pkg_config_output(&["--modversion"]) {
        return v.trim().to_string();
    }
    if let Ok(o) = Command::new("opencv_version").output()
        && o.status.success()
    {
        return String::from_utf8_lossy(&o.stdout).trim().to_string();
    }
    String::new()
}

fn include_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(cflags) = pkg_config_output(&["--cflags-only-I"]) {
        for part in cflags.split_whitespace() {
            if let Some(p) = part.strip_prefix("-I") {
                dirs.push(PathBuf::from(p));
            }
        }
    }
    if dirs.is_empty() {
        for d in [
            "/usr/local/include/opencv4",
            "/usr/include/opencv4",
            "/usr/include/opencv",
            "/usr/include/opencv5",
        ] {
            dirs.push(PathBuf::from(d));
        }
    }
    dirs
}

fn detect_module() -> &'static str {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=OPENCV_PKGCONFIG_NAME");
    println!("cargo:rerun-if-env-changed=OPENCV_LINK_LIBS");

    let version = opencv_version();
    let major = version
        .split('.')
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    if major == 0 {
        panic!(
            "rsophus requires OpenCV 4 to be installed, but could not detect an OpenCV version. \
             Install OpenCV 4 (e.g. via your package manager or build from source)."
        );
    }

    if major >= 5 {
        let minor = version.split('.').nth(1).unwrap_or("?");
        panic!(
            "rsophus is configured for OpenCV 4 only (detected OpenCV {major}.{minor}). \
             OpenCV 5 is not supported. Please install OpenCV 4."
        );
    }

    let dirs = include_dirs();
    let mut has_calib3d = false;
    let mut has_geometry = false;
    for d in &dirs {
        if d.join("opencv2/calib3d.hpp").exists() {
            has_calib3d = true;
        }
        if d.join("opencv2/geometry.hpp").exists() {
            has_geometry = true;
        }
    }
    if has_geometry {
        "geometry"
    } else if has_calib3d {
        "calib3d"
    } else {
        panic!(
            "rsophus requires an OpenCV 4 epipolar module (calib3d or geometry), but neither \
             opencv2/calib3d.hpp nor opencv2/geometry.hpp was found in the include paths."
        );
    }
}

fn main() {
    let module = detect_module();
    let version = opencv_version();
    println!(
        "cargo:warning=rsophus: detected OpenCV epipolar module `{module}` (opencv version: {version})"
    );
    println!("cargo::rustc-cfg=ocvrs_has_module_{module}");
    println!("cargo::rustc-check-cfg=cfg(ocvrs_has_module_geometry)");
    println!("cargo::rustc-check-cfg=cfg(ocvrs_has_module_calib3d)");

    // The opencv crate emits link directives for every OpenCV module even
    // when unused.  When combined with Bevy (another large dependency) the
    // linker's --as-needed pass can fail.  Re-emitting the critical
    // libraries at the end of the link line ensures they are seen.
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=opencv_core");
    let opt = std::path::Path::new("/opt/opencv4/usr/lib");
    if opt.exists() {
        println!("cargo:rustc-link-search=native=/opt/opencv4/usr/lib");
    }

    // Disable --as-needed so the linker keeps all referenced symbols even
    // if the first pass didn't mark the library as needed.
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
}
