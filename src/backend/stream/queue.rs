use super::driver::Driver;
use crate::error::{Error, Result};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Memory of the device, as the driver gave it.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub address: u64,
    pub bytes: u64,
}

/// What is known of the work of a queue.
#[derive(Default)]
pub struct State {
    /// The bytes of the staging memory that copies use which may not be done.
    staged: usize,
    /// Blocks that nobody holds any more, by their size.
    free: BTreeMap<u64, Vec<u64>>,
    /// The bytes of these blocks.
    freed: u64,
}

/// The work of a device in its order: a stream of the driver, and the memory that
/// this work uses.
///
/// The order makes keeping memory simple. A block that nobody holds any more is
/// given to the next who asks for one of its size, though work that uses it may
/// still be under way: whatever the new owner does comes after that work. Blocks
/// go back to the driver only when no work is under way.
pub struct Queue {
    pub driver: &'static Driver,
    device: c_int,
    context: *mut c_void,
    stream: *mut c_void,
    /// Memory of the host that the device copies from and to.
    staging: *mut u8,
    /// The most bytes of blocks that are kept for later.
    kept: u64,
    state: Mutex<State>,
}

// SAFETY: streams and contexts can be used from every thread, and the staging
// memory is only used under the lock of the state.
unsafe impl Send for Queue {}
// SAFETY: as above.
unsafe impl Sync for Queue {}

impl Queue {
    /// The size of the staging memory.
    const STAGING: usize = 16 << 20;

    /// The most bytes of one copy. A long one is done in parts, so that the host
    /// fills or empties one part of the staging memory while the device is busy
    /// with another.
    const PART: usize = 4 << 20;

    /// Blocks have sizes that are multiples of this, which is what the drivers take
    /// from the system at least.
    const GRANULE: u64 = 4096;

    /// How long a thread that waits stays awake: about as long as short work takes.
    const AWAKE: Duration = Duration::from_micros(200);

    /// The longest that it sleeps before it asks again.
    const SLEEP: Duration = Duration::from_millis(1);

    /// The queue of a device, which has `memory` bytes of memory.
    pub fn new(driver: &'static Driver, device: c_int, memory: u64) -> Result<Self> {
        let context = driver.vendor.context(driver, device)?;
        // (What fails from here on is given back by `drop`.)
        let mut queue = Self {
            driver,
            device,
            context,
            stream: null_mut(),
            staging: null_mut(),
            kept: memory / 8,
            state: Mutex::default(),
        };
        queue.enter()?;
        let (mut stream, mut staging) = (null_mut(), null_mut());
        // SAFETY: each writes one pointer; zero stands for no flags.
        unsafe {
            driver.check((driver.functions.create_stream)(&mut stream, 0), "making a stream")?;
            queue.stream = stream;
            let code = (driver.functions.allocate_host)(&mut staging, Self::STAGING, 0);
            driver.check(code, "allocating memory of the host for copies")?;
            queue.staging = staging.cast();
        }
        Ok(queue)
    }

    /// Makes the device the one that the calling thread works with.
    pub fn enter(&self) -> Result<()> {
        self.driver.expect_working(self.device)?;
        // SAFETY: the context is the one of the device.
        let code = unsafe { self.driver.vendor.enter(self.device, self.context) };
        // This fails for a device that exists only when the driver has given up.
        self.driver.check(code, "choosing the device").map_err(|error| self.driver.lose(self.device, error))
    }

    /// Takes the queue for the calling thread, which can call the driver then.
    pub fn lock(&self) -> Result<MutexGuard<'_, State>> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.enter()?;
        Ok(state)
    }

    /// The error of what a function gave, if it is one.
    fn check(&self, code: c_int, what: &str) -> Result<()> {
        self.judge(self.driver.check(code, what))
    }

    /// Looks into what went wrong: if the device cannot say afterwards how far it
    /// is, it is lost, and this was the reason.
    pub fn judge<T>(&self, result: Result<T>) -> Result<T> {
        result.map_err(|error| match self.is_done() {
            Ok(_) => error,
            Err(lost) => lost,
        })
    }

    /// Whether all work is done.
    fn is_done(&self) -> Result<bool> {
        // SAFETY: the stream is one of the driver.
        match unsafe { (self.driver.functions.query_stream)(self.stream) } {
            0 => Ok(true),
            Driver::NOT_READY => Ok(false),
            code => {
                let error = self.driver.check(code, "waiting for the device").expect_err("zero is handled above");
                Err(self.driver.lose(self.device, error))
            }
        }
    }

    /// Returns when all work is done.
    ///
    /// The drivers' own functions for this keep a processor busy, and do not all
    /// return when the device fails. So the stream is asked: all the time at
    /// first, and then after a part of the time that has passed.
    pub fn finish(&self, state: &mut State) -> Result<()> {
        let start = Instant::now();
        while !self.is_done()? {
            let passed = start.elapsed();
            match passed < Self::AWAKE {
                true => std::hint::spin_loop(),
                false => std::thread::sleep((passed / 16).min(Self::SLEEP)),
            }
        }
        state.staged = 0;
        Ok(())
    }

    /// Gives the blocks that nobody holds back to the driver, when all work is
    /// done.
    pub fn trim(&self, state: &mut State) -> Result<()> {
        self.finish(state)?;
        state.freed = 0;
        for address in std::mem::take(&mut state.free).into_values().flatten() {
            // SAFETY: the block came from the driver, nobody holds it, and the work
            // that used it is done.
            self.check(unsafe { (self.driver.functions.free)(address) }, "freeing memory")?;
        }
        Ok(())
    }

    /// A block of at least `bytes` bytes, with what was there before.
    pub fn take(&self, state: &mut State, bytes: u64) -> Result<Block> {
        let too_large = || Error::OutOfMemory(format!("the device has no block of {bytes} bytes"));
        let bytes = bytes.max(1).checked_next_multiple_of(Self::GRANULE).ok_or_else(too_large)?;
        // (One that is much larger would waste the rest.)
        let near = state.free.range(bytes..=bytes.saturating_add(bytes / 8)).next().map(|(size, _)| *size);
        if let Some(size) = near {
            let blocks = state.free.get_mut(&size).expect("found above");
            let address = blocks.pop().expect("a size is only there with a block");
            if blocks.is_empty() {
                state.free.remove(&size);
            }
            state.freed -= size;
            return Ok(Block { address, bytes: size });
        }
        let mut address = 0;
        let size = usize::try_from(bytes).map_err(|_| too_large())?;
        // SAFETY: writes one address.
        let mut allocate = || unsafe { (self.driver.functions.allocate)(&mut address, size) };
        let mut code = allocate();
        if code == Driver::OUT_OF_MEMORY {
            self.trim(state)?;
            code = allocate();
        }
        self.check(code, &format!("allocating {bytes} bytes"))?;
        Ok(Block { address, bytes })
    }

    /// Takes a block back. Work that uses it may be under way.
    pub fn give(&self, state: &mut State, block: Block) -> Result<()> {
        state.free.entry(block.bytes).or_default().push(block.address);
        state.freed += block.bytes;
        if state.freed > self.kept { self.trim(state) } else { Ok(()) }
    }

    /// Fills a block with zeros.
    pub fn clear(&self, block: &Block) -> Result<()> {
        // SAFETY: the block has this size, which is a multiple of four.
        let code = unsafe { (self.driver.functions.fill)(block.address, 0, block.bytes as usize / 4, self.stream) };
        self.check(code, "clearing memory")
    }

    /// Waits for the copies that use the staging memory, if there is no room for so
    /// many bytes next to them.
    fn make_room(&self, state: &mut State, bytes: usize) -> Result<()> {
        if state.staged + bytes > Self::STAGING { self.finish(state) } else { Ok(()) }
    }

    /// Room for a part of a copy in the staging memory.
    fn stage(&self, state: &mut State, bytes: usize) -> Result<*mut u8> {
        self.make_room(state, bytes)?;
        let start = state.staged;
        state.staged += bytes;
        // SAFETY: a part is not larger than the staging memory, so it lies inside.
        Ok(unsafe { self.staging.add(start) })
    }

    /// Copies from the host to the device.
    ///
    /// # Safety
    ///
    /// The bytes from `address` on lie in a block that the caller holds.
    pub unsafe fn write(&self, state: &mut State, mut address: u64, data: &[u8]) -> Result<()> {
        for part in data.chunks(Self::PART) {
            let staged = self.stage(state, part.len())?;
            // SAFETY: `stage` gave room for the part, which no copy uses; the
            // address is as the caller says.
            let code = unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), staged, part.len());
                (self.driver.functions.copy_to_device)(address, staged.cast(), part.len(), self.stream)
            };
            self.check(code, "copying to the device")?;
            address += part.len() as u64;
        }
        Ok(())
    }

    /// Copies from the device to the host.
    ///
    /// # Safety
    ///
    /// As for [`Queue::write`].
    pub unsafe fn read(&self, state: &mut State, mut address: u64, data: &mut [u8]) -> Result<()> {
        // As many parts as the staging memory holds, and then the next ones.
        for parts in data.chunks_mut(Self::STAGING) {
            self.make_room(state, parts.len())?;
            let mut staged = Vec::with_capacity(Self::STAGING / Self::PART);
            for part in parts.chunks_mut(Self::PART) {
                let from = self.stage(state, part.len())?;
                // SAFETY: as in `write`.
                let code =
                    unsafe { (self.driver.functions.copy_to_host)(from.cast(), address, part.len(), self.stream) };
                self.check(code, "copying from the device")?;
                address += part.len() as u64;
                staged.push((from, part));
            }
            self.finish(state)?;
            for (from, part) in staged {
                // SAFETY: the copy to there is done, and has the length of the part.
                unsafe { std::ptr::copy_nonoverlapping(from, part.as_mut_ptr(), part.len()) };
            }
        }
        Ok(())
    }

    /// Starts blocks of invocations of a function.
    ///
    /// # Safety
    ///
    /// The function is one of a module that is loaded and takes one parameter, which
    /// `parameter` points to. What the kernel reaches with it is held until this
    /// returns.
    pub unsafe fn launch(
        &self,
        function: *mut c_void,
        blocks: [c_uint; 3],
        block: [c_uint; 3],
        parameter: *const c_void,
    ) -> Result<()> {
        let mut parameters = [parameter.cast_mut()];
        // SAFETY: as the caller says. The driver copies the parameter.
        let code = unsafe {
            (self.driver.functions.launch)(
                function,
                blocks[0],
                blocks[1],
                blocks[2],
                block[0],
                block[1],
                block[2],
                0,
                self.stream,
                parameters.as_mut_ptr(),
                null_mut(),
            )
        };
        self.check(code, "starting a kernel")
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // What cannot be given back stays with the driver, which has given up then.
        let Ok(mut state) = self.lock() else { return };
        let functions = &self.driver.functions;
        // (A null pointer is what `new` did not get to.)
        if !self.stream.is_null() && self.trim(&mut state).is_ok() {
            // SAFETY: all work is done, and nobody else has the queue.
            unsafe { (functions.destroy_stream)(self.stream) };
        }
        if !self.staging.is_null() {
            // SAFETY: as above.
            unsafe { (functions.free_host)(self.staging.cast()) };
        }
    }
}
