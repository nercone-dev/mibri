//! The parts of Metal that the backend uses, under the names that Metal gives
//! them.

use super::layer::CAMetalDrawable;
use super::objc::{Object, Text};
use crate::error::{Error, Result};
use crate::system::Library;
use std::ffi::c_void;
use std::sync::OnceLock;

/// A GPU.
#[derive(Clone, Debug)]
pub struct MTLDevice(Object);

// SAFETY: Apple lets every thread use a device.
unsafe impl Send for MTLDevice {}
// SAFETY: as above.
unsafe impl Sync for MTLDevice {}

impl MTLDevice {
    /// `MTLGPUFamilyMetal3`: what every GPU of the last years can do.
    pub const FAMILY_METAL3: isize = 5001;

    /// The longest side of a texture on every GPU of that family.
    pub const TEXTURE: u32 = 16384;

    /// `MTLLanguageVersion3_2`, the first with fences for threads.
    const LANGUAGE: usize = (3 << 16) + 2;
    /// `MTLMathModeSafe`: floats are computed as the source says.
    const MATH_SAFE: isize = 0;
    /// `MTLMathFloatingPointFunctionsPrecise`.
    const FUNCTIONS_PRECISE: isize = 1;
    /// `MTLResourceStorageModeShared`: the host sees the memory.
    const STORAGE_SHARED: usize = 0;

    /// The framework, which stays loaded: its objects may live to the end of the
    /// program.
    fn framework() -> Option<&'static Library> {
        static METAL: OnceLock<Option<Library>> = OnceLock::new();
        METAL.get_or_init(|| Library::open(&["/System/Library/Frameworks/Metal.framework/Metal"]).ok()).as_ref()
    }

    /// The GPUs of this machine, in the order of Metal. None where Metal is
    /// missing.
    pub fn all() -> Vec<Self> {
        let Some(framework) = Self::framework() else { return Vec::new() };
        type Devices = unsafe extern "C" fn() -> *mut c_void;
        // SAFETY: both functions take nothing and give an object that the caller
        // owns: an `NSArray` of devices, or the one device that some systems have.
        unsafe {
            if let Ok(all) = framework.function::<Devices>(c"MTLCopyAllDevices") {
                let Some(devices) = Object::owned(all()) else { return Vec::new() };
                let count: usize = devices.send(c"count", ());
                let device = |index: usize| devices.send_for_shared(c"objectAtIndex:", (index,)).map(Self);
                return (0..count).filter_map(device).collect();
            }
            let default = framework.function::<Devices>(c"MTLCreateSystemDefaultDevice").ok();
            default.and_then(|default| Object::owned(default())).map(Self).into_iter().collect()
        }
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    pub fn name(&self) -> String {
        // SAFETY: a device gives its name as an `NSString`.
        unsafe { self.0.send_for_shared(c"name", ()).map_or_else(String::new, |name| Text::read(&name)) }
    }

    /// Whether the GPU is of a family (`MTLGPUFamily`).
    pub fn supports_family(&self, family: isize) -> bool {
        // SAFETY: the method takes a number and gives a `BOOL`.
        let answer: u8 = unsafe { self.0.send(c"supportsFamily:", (family,)) };
        answer != 0
    }

    /// Whether kernels can be compiled so that floats are computed as the source
    /// says. Systems before 2024 cannot.
    pub fn has_math_modes() -> bool {
        Object::new(c"MTLCompileOptions").is_some_and(|options| options.responds_to(c"setMathMode:"))
    }

    /// The memory that the system would let this program use on the GPU, or zero
    /// if it does not say.
    pub fn recommended_max_working_set_size(&self) -> u64 {
        match self.0.responds_to(c"recommendedMaxWorkingSetSize") {
            // SAFETY: the method exists, takes nothing and gives 64 bits.
            true => unsafe { self.0.send(c"recommendedMaxWorkingSetSize", ()) },
            false => 0,
        }
    }

    /// The most bytes of one buffer.
    pub fn max_buffer_length(&self) -> usize {
        // SAFETY: the method takes nothing and gives a number.
        unsafe { self.0.send(c"maxBufferLength", ()) }
    }

    /// Memory of `length` bytes that are zero, which the host sees, too.
    pub fn new_buffer(&self, length: usize) -> Option<MTLBuffer> {
        // SAFETY: the method takes a length and options, and gives a buffer that
        // the caller owns, or null.
        unsafe { self.0.send_for_owned(c"newBufferWithLength:options:", (length, Self::STORAGE_SHARED)).map(MTLBuffer) }
    }

    /// Memory with a copy of `bytes`.
    pub fn new_buffer_with_bytes(&self, bytes: &[u8]) -> Option<MTLBuffer> {
        let arguments = (bytes.as_ptr().cast::<c_void>(), bytes.len(), Self::STORAGE_SHARED);
        // SAFETY: the method copies as many bytes as it is told, and gives a
        // buffer that the caller owns, or null.
        unsafe { self.0.send_for_owned(c"newBufferWithBytes:length:options:", arguments).map(MTLBuffer) }
    }

    pub fn new_command_queue(&self) -> Option<MTLCommandQueue> {
        // SAFETY: the method takes nothing and gives a queue that the caller owns.
        unsafe { self.0.send_for_owned(c"newCommandQueue", ()).map(MTLCommandQueue) }
    }

    /// What Metal says about a failure.
    fn message(error: *mut c_void) -> String {
        // SAFETY: Metal gave null or an `NSError`, which describes itself with an
        // `NSString`.
        unsafe {
            let description =
                Object::shared(error).and_then(|error| error.send_for_shared(c"localizedDescription", ()));
            description.map_or_else(|| "Metal gave no reason".to_owned(), |description| Text::read(&description))
        }
    }

    /// Compiles the function `entry` of a source in the Metal Shading Language,
    /// with floats that are computed as the source says.
    pub fn new_compute_pipeline_state(&self, source: &str, entry: &str) -> Result<MTLComputePipelineState> {
        let missing = || Error::Unavailable("Foundation gives no objects".to_owned());
        let (source, entry) = (Text::object(source).ok_or_else(missing)?, Text::object(entry).ok_or_else(missing)?);
        let options = Object::new(c"MTLCompileOptions").ok_or_else(missing)?;
        if !options.responds_to(c"setMathMode:") {
            return Err(Error::Unavailable("this system compiles no kernels whose floats are exact".to_owned()));
        }
        let mut error = std::ptr::null_mut::<c_void>();
        // SAFETY: the setters take a number each. The other methods take objects
        // of the kinds that these are and a place for an error, and give an object
        // that the caller owns, or null and an error.
        unsafe {
            options.send::<()>(c"setLanguageVersion:", (Self::LANGUAGE,));
            options.send::<()>(c"setMathMode:", (Self::MATH_SAFE,));
            options.send::<()>(c"setMathFloatingPointFunctions:", (Self::FUNCTIONS_PRECISE,));
            let arguments = (source.as_ptr(), options.as_ptr(), &raw mut error);
            let library = self.0.send_for_owned(c"newLibraryWithSource:options:error:", arguments);
            let library = library.ok_or_else(|| Error::Compile(Self::message(error)))?;
            let function = library.send_for_owned(c"newFunctionWithName:", (entry.as_ptr(),));
            let function =
                function.ok_or_else(|| Error::Compile("the source has no function for the kernel".to_owned()))?;
            let arguments = (function.as_ptr(), &raw mut error);
            let pipeline = self.0.send_for_owned(c"newComputePipelineStateWithFunction:error:", arguments);
            pipeline.map(MTLComputePipelineState).ok_or_else(|| Error::Compile(Self::message(error)))
        }
    }
}

/// Memory of a GPU.
#[derive(Debug)]
pub struct MTLBuffer(Object);

// SAFETY: Apple lets every thread use a buffer. Who reads and writes its bytes
// when is up to the one who holds it.
unsafe impl Send for MTLBuffer {}
// SAFETY: as above.
unsafe impl Sync for MTLBuffer {}

impl MTLBuffer {
    pub fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// The first byte, as the host sees it.
    pub fn contents(&self) -> *mut u8 {
        // SAFETY: the method takes nothing and gives a pointer.
        let contents: *mut c_void = unsafe { self.0.send(c"contents", ()) };
        contents.cast()
    }
}

/// A picture in the form that a GPU draws to.
#[derive(Debug)]
pub struct MTLTexture(pub(super) Object);

impl MTLTexture {
    /// The width and the height in pixels.
    pub fn size(&self) -> [usize; 2] {
        // SAFETY: the methods take nothing and give a number.
        unsafe { [self.0.send(c"width", ()), self.0.send(c"height", ())] }
    }
}

/// A kernel that a GPU can run.
#[derive(Debug)]
pub struct MTLComputePipelineState(Object);

// SAFETY: a pipeline state never changes, and Apple lets every thread use one.
unsafe impl Send for MTLComputePipelineState {}
// SAFETY: as above.
unsafe impl Sync for MTLComputePipelineState {}

impl MTLComputePipelineState {
    /// The most invocations that one group of the kernel can have.
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        // SAFETY: the method takes nothing and gives a number.
        unsafe { self.0.send(c"maxTotalThreadsPerThreadgroup", ()) }
    }
}

/// Where command buffers come from, and what runs them in their order.
#[derive(Debug)]
pub struct MTLCommandQueue(Object);

// SAFETY: Apple lets every thread use a queue.
unsafe impl Send for MTLCommandQueue {}
// SAFETY: as above.
unsafe impl Sync for MTLCommandQueue {}

impl MTLCommandQueue {
    /// A new command buffer, which keeps what it uses alive. This waits while the
    /// queue has as many as it can hold.
    pub fn command_buffer(&self) -> Option<MTLCommandBuffer> {
        // SAFETY: the method takes nothing and gives a command buffer.
        unsafe { self.0.send_for_shared(c"commandBuffer", ()).map(MTLCommandBuffer) }
    }
}

/// Work for a GPU, which runs after it was committed. One thread at a time uses
/// it.
#[derive(Debug)]
pub struct MTLCommandBuffer(Object);

// SAFETY: a command buffer can go to another thread, which Apple allows as long
// as only one uses it at a time.
unsafe impl Send for MTLCommandBuffer {}

impl MTLCommandBuffer {
    pub fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// `MTLCommandBufferStatusCompleted` and `MTLCommandBufferStatusError`.
    const COMPLETED: usize = 4;
    const ERROR: usize = 5;
    /// `MTLCommandBufferErrorBlacklisted`, `OutOfMemory` and `DeviceRemoved`.
    const ACCESS_REVOKED: isize = 4;
    const OUT_OF_MEMORY: isize = 8;
    const DEVICE_REMOVED: isize = 11;

    /// Begins the one encoder of the buffer.
    pub fn compute_command_encoder(&self) -> Option<MTLComputeCommandEncoder> {
        // SAFETY: the method takes nothing and gives an encoder.
        unsafe { self.0.send_for_shared(c"computeCommandEncoder", ()).map(MTLComputeCommandEncoder) }
    }

    /// Copies rows of pixels of four bytes from a buffer to a texture of the same
    /// size.
    pub fn copy_to_texture(&self, pixels: &MTLBuffer, offset: usize, texture: &MTLTexture, size: MTLSize) {
        let row = size.width * 4;
        // SAFETY: the methods take what they are given here: a buffer with the
        // place, the lengths and the size of the picture in it, and a texture with
        // the slice, the level and the position to copy to.
        unsafe {
            let Some(encoder) = self.0.send_for_shared(c"blitCommandEncoder", ()) else { return };
            let source = (pixels.0.as_ptr(), offset, row, row * size.height, size);
            let target = (texture.0.as_ptr(), 0usize, 0usize, MTLSize { width: 0, height: 0, depth: 0 });
            encoder.send::<()>(
                c"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
                (source.0, source.1, source.2, source.3, source.4, target.0, target.1, target.2, target.3),
            );
            encoder.send::<()>(c"endEncoding", ());
        }
    }

    /// Shows a drawable when the work of the buffer is done.
    pub fn present_drawable(&self, drawable: &CAMetalDrawable) {
        // SAFETY: the method takes a drawable and gives nothing.
        unsafe { self.0.send(c"presentDrawable:", (drawable.0.as_ptr(),)) }
    }

    /// Gives the work to the GPU. The encoder has ended.
    pub fn commit(&self) {
        // SAFETY: the method takes and gives nothing.
        unsafe { self.0.send(c"commit", ()) }
    }

    /// Returns when the work that was committed is over.
    pub fn wait_until_completed(&self) {
        // SAFETY: the method takes and gives nothing.
        unsafe { self.0.send(c"waitUntilCompleted", ()) }
    }

    fn status(&self) -> usize {
        // SAFETY: the method takes nothing and gives a number.
        unsafe { self.0.send(c"status", ()) }
    }

    /// Whether the work is over, in one way or the other.
    pub fn is_over(&self) -> bool {
        self.status() >= Self::COMPLETED
    }

    /// Why the work failed, if it did.
    pub fn failure(&self) -> Option<Error> {
        if self.status() != Self::ERROR {
            return None;
        }
        // SAFETY: a buffer gives its error as an `NSError`, which has a number.
        let (code, message) = unsafe {
            let error: *mut c_void = self.0.send(c"error", ());
            let code = Object::shared(error).map_or(0, |error| error.send::<isize>(c"code", ()));
            (code, MTLDevice::message(error))
        };
        Some(match code {
            Self::OUT_OF_MEMORY => Error::OutOfMemory(message),
            Self::ACCESS_REVOKED | Self::DEVICE_REMOVED => Error::DeviceLost(message),
            _ => Error::Unavailable(format!("the GPU gave up some work: {message}")),
        })
    }
}

/// The grid of one dispatch, or the shape of a group.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    pub const fn new([width, height, depth]: [u32; 3]) -> Self {
        Self { width: width as usize, height: height as usize, depth: depth as usize }
    }
}

/// Writes runs of kernels into a command buffer.
#[derive(Debug)]
pub struct MTLComputeCommandEncoder(Object);

// SAFETY: as for the command buffer.
unsafe impl Send for MTLComputeCommandEncoder {}

impl MTLComputeCommandEncoder {
    pub fn set_compute_pipeline_state(&self, pipeline: &MTLComputePipelineState) {
        // SAFETY: the method takes a pipeline state and gives nothing.
        unsafe { self.0.send(c"setComputePipelineState:", (pipeline.0.as_ptr(),)) }
    }

    /// Binds a buffer, from the byte `offset` on, to the place `index`.
    pub fn set_buffer(&self, buffer: &MTLBuffer, offset: usize, index: usize) {
        // SAFETY: the method takes a buffer and two numbers, and gives nothing.
        unsafe { self.0.send(c"setBuffer:offset:atIndex:", (buffer.0.as_ptr(), offset, index)) }
    }

    /// Binds a copy of a few bytes to the place `index`.
    pub fn set_bytes(&self, bytes: &[u8], index: usize) {
        // SAFETY: the method copies as many bytes as it is told, and gives nothing.
        unsafe { self.0.send(c"setBytes:length:atIndex:", (bytes.as_ptr().cast::<c_void>(), bytes.len(), index)) }
    }

    /// Runs the kernel that is set once for each position of `grid`, in groups of
    /// at most `group`.
    pub fn dispatch_threads(&self, grid: MTLSize, group: MTLSize) {
        // SAFETY: the method takes two sizes by value and gives nothing.
        unsafe { self.0.send(c"dispatchThreads:threadsPerThreadgroup:", (grid, group)) }
    }

    pub fn end_encoding(&self) {
        // SAFETY: the method takes and gives nothing.
        unsafe { self.0.send(c"endEncoding", ()) }
    }
}
