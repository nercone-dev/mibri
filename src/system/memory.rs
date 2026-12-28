//! The memory of the machine.

/// Memory there is, and how much of it is left, in bytes.
///
/// Both change while programs run: what was free when it was asked for may be
/// taken when it is needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStatus {
    /// All that is built in.
    pub total: u64,
    /// What can still be allocated without taking memory from other programs.
    /// Caches that the system gives up when memory is needed count as
    /// available.
    pub available: u64,
}

impl MemoryStatus {
    /// The memory of the machine itself. `None` where it is not known how to
    /// ask. That a program or container is allowed less is not seen here.
    ///
    /// [`Device::memory`](crate::Device::memory) tells about a device.
    pub fn of_host() -> Option<Self> {
        System::status()
    }
}

/// The system's own ways to tell.
pub(crate) struct System;

#[cfg(any(target_os = "linux", target_os = "android"))]
impl System {
    fn status() -> Option<MemoryStatus> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let find = |name: &str| -> Option<u64> {
            let line = text.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?;
            line.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
        };
        Some(MemoryStatus { total: find("MemTotal")?, available: find("MemAvailable")? })
    }
}

#[cfg(target_vendor = "apple")]
impl System {
    /// The first 152 bytes of `vm_statistics64`, whose size Mach is told in
    /// numbers of four bytes.
    const LENGTH: usize = 38;

    fn status() -> Option<MemoryStatus> {
        use std::sync::OnceLock;
        /// `HOST_VM_INFO64`
        const STATISTICS: i32 = 4;
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_statistics64(host: u32, flavor: i32, information: *mut u32, count: *mut u32) -> i32;
            fn host_page_size(host: u32, size: *mut usize) -> i32;
        }
        let total = System::number(c"hw.memsize")?;
        let (mut numbers, mut count, mut page) = ([0u32; Self::LENGTH], Self::LENGTH as u32, 0usize);
        // SAFETY: the declarations follow `mach/mach_host.h`; no more numbers
        // are written than the count says, and one page size.
        let failed = unsafe {
            // Each call adds a reference to the port, so one has to do.
            static HOST: OnceLock<u32> = OnceLock::new();
            let host = *HOST.get_or_init(|| mach_host_self());
            host_statistics64(host, STATISTICS, numbers.as_mut_ptr(), &mut count) != 0
                || host_page_size(host, &mut page) != 0
        };
        // Places in the structure: pages that cannot be moved out, purgeable
        // ones, those the compressor holds, and those without a file.
        let [wired, purgeable, compressed, internal] = [3, 22, 32, 35].map(|i: usize| numbers[i] as u64);
        if failed || count < 36 {
            return None;
        }
        // As the Activity Monitor counts: files that are cached are free.
        let used = wired + compressed + internal.saturating_sub(purgeable);
        Some(MemoryStatus { total, available: total.saturating_sub(used * page as u64) })
    }
}

#[cfg(target_os = "freebsd")]
impl System {
    fn status() -> Option<MemoryStatus> {
        let page = System::number(c"hw.pagesize")?;
        let pages = System::number(c"vm.stats.vm.v_free_count")? + System::number(c"vm.stats.vm.v_inactive_count")?;
        Some(MemoryStatus { total: System::number(c"hw.physmem")?, available: pages.saturating_mul(page) })
    }
}

#[cfg(any(target_vendor = "apple", target_os = "freebsd"))]
impl System {
    /// Puts something the kernel knows into `out`, and gives its size.
    fn ask(name: &std::ffi::CStr, out: &mut [u8]) -> Option<usize> {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                old_size: *mut usize,
                new: *const c_void,
                new_size: usize,
            ) -> c_int;
        }
        let mut size = out.len();
        // SAFETY: the declaration follows `sys/sysctl.h`, and no more is
        // written than the size says.
        let code = unsafe { sysctlbyname(name.as_ptr(), out.as_mut_ptr().cast(), &mut size, std::ptr::null(), 0) };
        (code == 0 && size <= out.len()).then_some(size)
    }

    /// A number of the kernel's, of four or eight bytes.
    pub fn number(name: &std::ffi::CStr) -> Option<u64> {
        let mut bytes = [0u8; 8];
        match Self::ask(name, &mut bytes)? {
            4 => Some(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64),
            8 => Some(u64::from_ne_bytes(bytes)),
            _ => None,
        }
    }

    /// A text of the kernel's, of less than 256 bytes.
    #[cfg(all(feature = "cpu", target_vendor = "apple"))]
    pub fn text(name: &std::ffi::CStr) -> Option<String> {
        let mut bytes = [0u8; 256];
        let size = Self::ask(name, &mut bytes)?;
        let text = std::ffi::CStr::from_bytes_until_nul(&bytes[..size]).ok()?;
        Some(text.to_string_lossy().into_owned())
    }
}

#[cfg(windows)]
impl System {
    fn status() -> Option<MemoryStatus> {
        /// `MEMORYSTATUSEX`
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total: u64,
            available: u64,
            others: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let length = size_of::<Status>() as u32;
        let mut status = Status { length, load: 0, total: 0, available: 0, others: [0; 5] };
        // SAFETY: the declaration follows `sysinfoapi.h`, and the structure
        // has the length it says.
        let done = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        done.then_some(MemoryStatus { total: status.total, available: status.available })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple", target_os = "freebsd", windows)))]
impl System {
    fn status() -> Option<MemoryStatus> {
        None
    }
}
