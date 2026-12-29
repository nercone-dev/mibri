//! How a device is opened.

use crate::device::{BackendKind, Engines, FileCache};
use crate::precompile::{Precompiled, PrecompiledCode};

/// How a device is opened.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceOptions {
    /// Threads the CPU backend uses; [`DeviceOptions::usual_threads`] if `None`.
    pub threads: Option<usize>,
    /// Lanes in a subgroup on the CPU backend, a power of two from 4 to 32. If
    /// `None`, as many as are fastest: 8 for machine code, 32 for the
    /// interpreter.
    pub cpu_subgroup_size: Option<u32>,
    /// Kernels that were compiled with the program ([`precompiled!`]). The device
    /// uses those it finds here, and takes the next [`Engine`](crate::Engine) for
    /// all others.
    ///
    /// [`precompiled!`]: crate::precompiled
    pub precompiled: Vec<&'static Precompiled>,
    /// How kernels may run. A program that must not make code turns `jit` off, and
    /// one that is to find out which kernels its build script does not know takes
    /// [`Engines::only`] those that are precompiled.
    pub engines: Engines,
    /// Turns on the validation layer of Vulkan, where it is installed; other
    /// backends have none. Slow; for finding mistakes in Mibri itself.
    pub validation: bool,
    /// Bytes of memory for the triangles of a draw on devices without
    /// rendering hardware. A draw with more of them takes several steps.
    pub raster_memory: u64,
    /// Bytes of device memory that algorithms and draws without rendering
    /// hardware leave for the next ones, at most. What one needs beyond that is
    /// allocated each time.
    pub kept_memory: u64,
    /// Compiled kernels, and pairs of shaders, that are kept, at most. Beyond
    /// that the one that was not used the longest is let go, and compiled again
    /// when it is needed: so a program that makes ever new ones, as with a
    /// `#[constant]` of many values, does not take ever more memory.
    pub kept_programs: usize,
    /// Bytes that are taken from the driver at once, at most, where Mibri
    /// divides memory itself: with Vulkan, whose drivers allow only some
    /// thousands of allocations. The first blocks are smaller, so that little
    /// use takes little memory. Buffers larger than the next block, or than
    /// half of this size, get memory of their own.
    ///
    /// A block goes back to the driver when nothing in it is used any more,
    /// except for one of each kind of memory, which is kept for what comes until
    /// memory is short. Small blocks go back sooner, large ones cost fewer allocations.
    /// The size is held to 4 to 256 MiB.
    pub memory_block: u64,
    /// Where compiled kernels are kept, so that they need not be compiled
    /// again when the program runs the next time. `None` writes nothing.
    ///
    /// Only HIP makes use of it: the drivers of the other backends compile
    /// fast, or keep what they compile by themselves. The device runs what is
    /// in the directory, so only people you trust should be able to write to
    /// it.
    pub program_cache: Option<FileCache>,
}

impl DeviceOptions {
    /// Whether the driver of a GPU can get the code of any kernel through this backend.
    pub(crate) fn gives_code(&self, backend: BackendKind) -> bool {
        let is_for = |code: &PrecompiledCode| matches!(code, PrecompiledCode::Bytes(of, _) if *of == backend);
        let mut kernels = self.precompiled.iter().flat_map(|precompiled| precompiled.kernels());
        self.engines.jit || (self.engines.precompiled && kernels.any(|kernel| is_for(&kernel.code)))
    }

    /// The threads that the CPU backend uses if nobody says: one for each core,
    /// or, where Mibri cannot tell what a core is (Windows, FreeBSD), as many as
    /// the machine runs at once. The two threads of a core share its vector units,
    /// so that a second one mostly takes from the first.
    pub fn usual_threads() -> usize {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        threads.min(Self::cores().unwrap_or(usize::MAX)).max(1)
    }

    /// The cores that the program may run on.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn cores() -> Option<usize> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
        let mut cores = std::collections::HashSet::new();
        for range in allowed.trim().split(',') {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            for cpu in first.parse::<u32>().ok()?..=last.parse::<u32>().ok()? {
                // (Those that are not in use have no such file.)
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
                cores.extend(std::fs::read_to_string(path));
            }
        }
        (!cores.is_empty()).then_some(cores.len())
    }

    #[cfg(target_vendor = "apple")]
    fn cores() -> Option<usize> {
        crate::system::System::number(c"hw.physicalcpu").map(|cores| cores as usize)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    fn cores() -> Option<usize> {
        None
    }
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            threads: None,
            cpu_subgroup_size: None,
            precompiled: Vec::new(),
            engines: Engines::ALL,
            validation: false,
            raster_memory: 32 << 20,
            kept_memory: 64 << 20,
            kept_programs: 4096,
            memory_block: 256 << 20,
            program_cache: None,
        }
    }
}
