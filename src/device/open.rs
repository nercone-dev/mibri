//! Which devices there are, and which one a program gets.

use super::{BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions};
use crate::backend::Backends;
use crate::error::{Error, Result};

impl Device {
    /// Every device of this machine, the best ones for general use first.
    ///
    /// This loads the drivers of all backends, which takes time and memory that stay
    /// with the program. [`list_of`](Self::list_of) and the functions that open a device
    /// only load those they need.
    pub fn list() -> Vec<DeviceInfo> {
        Self::ranked(&BackendKind::ALL).collect()
    }

    /// Every device of one backend, the best ones first.
    pub fn list_of(backend: BackendKind) -> Vec<DeviceInfo> {
        Self::ranked(&[backend]).collect()
    }

    /// The devices of these backends, the best ones first: graphics cards in the order of
    /// the backends, then the processor, then drivers that draw on the processor. A backend is
    /// only asked when all better devices were taken.
    fn ranked(backends: &[BackendKind]) -> impl Iterator<Item = DeviceInfo> {
        let mut software = Vec::new();
        let mut backends = backends.iter();
        let mut known = Vec::new().into_iter();
        std::iter::from_fn(move || {
            loop {
                if let Some(info) = known.next() {
                    return Some(info);
                }
                let Some(backend) = backends.next() else {
                    known = std::mem::take(&mut software).into_iter();
                    return known.next();
                };
                let (slow, mut fast): (Vec<_>, Vec<_>) =
                    Backends::list(*backend).into_iter().partition(|info| info.kind == DeviceKind::Software);
                fast.sort_by_key(|info| (info.kind, info.index));
                software.extend(slow);
                known = fast.into_iter();
            }
        })
    }

    /// Opens the best device, or the best one of the backend named by the
    /// environment variable `MIBRI_BACKEND`, if that is not empty. One that does not open
    /// is passed over: [`info`](Self::info) tells which one it became.
    pub fn new() -> Result<Self> {
        Self::with_options(DeviceOptions::default())
    }

    /// The same with options. GPUs that could run no kernel with these
    /// [`engines`](DeviceOptions::engines) are passed over, too. If no device opens, the
    /// error is that of the best one.
    pub fn with_options(options: DeviceOptions) -> Result<Self> {
        let Some(name) = std::env::var_os("MIBRI_BACKEND").filter(|name| !name.is_empty()) else {
            let missing = Error::Unavailable("no device was found".to_owned());
            return Self::open_best(&BackendKind::ALL, &options, missing);
        };
        let backend = name.to_str().and_then(BackendKind::from_name);
        let backend = backend.ok_or_else(|| Error::Invalid(format!("MIBRI_BACKEND names no backend: {name:?}")))?;
        let missing = Error::Unavailable(format!("no {backend} device was found, which MIBRI_BACKEND asks for"));
        Self::open_best(&[backend], &options, missing)
    }

    /// Opens the first device of a backend.
    pub fn with_backend(backend: BackendKind) -> Result<Self> {
        let info = Self::ranked(&[backend]).next();
        let info = info.ok_or_else(|| Error::Unavailable(format!("no {backend} device was found")))?;
        Self::open(&info, DeviceOptions::default())
    }

    /// Opens the best device of these backends that can be opened. `missing` is the error
    /// if there is none at all.
    fn open_best(backends: &[BackendKind], options: &DeviceOptions, missing: Error) -> Result<Self> {
        // (Of processors, their backend knows more: it opens where it can run something.)
        let runs_something = |info: &DeviceInfo| info.backend == BackendKind::CPU || options.gives_code(info.backend);
        let (mut refused, mut is_idle) = (None, false);
        for info in Self::ranked(backends) {
            if !runs_something(&info) {
                is_idle = true;
                continue;
            }
            match Self::open(&info, options.clone()) {
                Ok(device) => return Ok(device),
                Err(error) => _ = refused.get_or_insert(error),
            }
        }
        let engines = options.engines;
        Err(refused.unwrap_or_else(|| {
            if is_idle {
                Error::Unavailable(format!("no device that was found runs kernels with these engines: {engines}"))
            } else {
                missing
            }
        }))
    }

    /// Opens one of the devices [`Device::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        // SAFETY: Mibri's own backends do what they should.
        unsafe { Self::from_backend(Backends::open(info, &options, true)?, &options) }
    }

    /// Opens a device whose kernels do not check that indices are inside of
    /// buffers and arrays, which costs a comparison per access.
    ///
    /// # Safety
    ///
    /// Every kernel and shader run on the device must stay inside of the buffers and
    /// arrays it is given.
    pub unsafe fn open_unchecked(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        // SAFETY: Mibri's own backends do what they should.
        unsafe { Self::from_backend(Backends::open(info, &options, false)?, &options) }
    }
}
