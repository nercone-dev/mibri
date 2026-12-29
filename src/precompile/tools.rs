//! Compilers for GPUs that have to be installed on the machine that builds.

use super::Format;
use crate::compile::c::CWriter;
use crate::ir::Kernel;
use std::path::Path;
use std::process::Command;

/// The compilers of Apple and AMD.
pub(super) struct Tools;

impl Tools {
    /// Compiles with the tools of Xcode, which have to be installed.
    pub(super) fn metal_library(kernel: &Kernel, source: &[u8], path: &Path) -> Result<Vec<u8>, String> {
        let system = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| "macos".to_owned());
        let kind = std::env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
        let has_tensors = CWriter::has_tensors(kernel);
        let (sdk, name, oldest, suffix) = match (system.as_str(), kind.as_str()) {
            ("ios", "macabi") => ("macosx", "ios", "18.0", "-macabi"),
            ("ios", "sim") => ("iphonesimulator", "ios", "18.0", "-simulator"),
            ("ios", _) => ("iphoneos", "ios", "18.0", ""),
            ("tvos", "sim") => ("appletvsimulator", "tvos", "18.0", "-simulator"),
            ("tvos", _) => ("appletvos", "tvos", "18.0", ""),
            ("visionos", "sim") => ("xrsimulator", "xros", "2.0", "-simulator"),
            ("visionos", _) => ("xros", "xros", "2.0", ""),
            _ => ("macosx", "macos", "15.0", ""),
        };
        // The oldest system that Mibri runs on, so that the library does not ask for the
        // newest, or that has the tensors (`MetalBackend::has_tensors`). For older ones
        // Apple's headers take another way, whose products are wrong, without a warning.
        let version = if has_tensors { "26.2" } else { oldest };
        let target = format!("{name}{version}{suffix}");
        let [from, to] = ["metal", "metallib"].map(|extension| path.with_extension(extension));
        std::fs::write(&from, source).map_err(|error| error.to_string())?;
        let version = if has_tensors { "metal4.0" } else { "metal3.2" };
        let result = Command::new("xcrun")
            .args(["-sdk", sdk, "metal", &format!("-std={version}"), "-target", &format!("air64-apple-{target}")])
            // The same as `Context::library` of the Metal backend asks for.
            .args(["-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise", "-fpreserve-invariance"])
            .args(["-w", "-o"])
            .args([&to, &from])
            .output();
        let output = result.map_err(|error| error.to_string())?;
        let library = if output.status.success() {
            std::fs::read(&to).map_err(|error| error.to_string())
        } else {
            Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
        };
        [from, to].iter().for_each(|file| {
            let _ = std::fs::remove_file(file);
        });
        library
    }

    #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
    pub(super) fn hip_code(format: &Format, kernel: &Kernel, source: &[u8]) -> crate::Result<Vec<u8>> {
        crate::backend::hip::HIPBackend::compile_source(&kernel.name, source, &format.options())
    }

    #[cfg(not(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64")))]
    pub(super) fn hip_code(_format: &Format, _kernel: &Kernel, _source: &[u8]) -> crate::Result<Vec<u8>> {
        Err(crate::Error::Unavailable(
            "kernels for HIP are compiled on Linux or Windows, with the feature `hip`".to_owned(),
        ))
    }
}
