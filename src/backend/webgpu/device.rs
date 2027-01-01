use super::glue;
use super::page::Task;
use crate::backend::{Arguments, Backend, BufferArgument, Later, Memory, Presenter, Program};
use crate::compile::Format;
use crate::compile::wgsl::Writer;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, Engine, Engines, PixelOrder, Screen, Window};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Parameter, Target};
use crate::precompile::{Code, Precompiled};
use crate::system::Blocking;
use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, ThreadId};

/// Something that `mibri.js` keeps for the program, by its number.
///
/// Threads of WebAssembly are workers, and each has objects of its own: a number
/// means nothing to the others.
#[derive(Debug)]
struct Object {
    number: u32,
    thread: ThreadId,
}

impl Object {
    fn new(number: u32) -> Self {
        Self { number, thread: thread::current().id() }
    }

    fn number(&self) -> Result<u32> {
        match thread::current().id() == self.thread {
            true => Ok(self.number),
            false => Err(Error::Unavailable("a device of WebGPU works for the thread that opened it alone".to_owned())),
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // (What another thread drops stays until the page is closed.)
        if let Ok(number) = self.number() {
            glue::release(number);
        }
    }
}

/// A device of a browser.
pub struct WebGPUBackend {
    info: DeviceInfo,
    target: Target,
    engines: Engines,
    precompiled: Vec<&'static Precompiled>,
    /// The most bytes of a buffer.
    room: u64,
    queue: Arc<Object>,
}

impl WebGPUBackend {
    /// The most groups along one direction of one dispatch.
    const GROUPS: u32 = 65535;

    /// The device that the browser takes for the fastest, or none where the program
    /// cannot wait for the answer.
    pub fn list() -> Vec<DeviceInfo> {
        Blocking::wait(Self::find()).into_iter().collect()
    }

    /// As [`WebGPUBackend::list`], for programs that cannot wait.
    pub async fn find() -> Result<DeviceInfo> {
        let task = Task::new(glue::find());
        task.end().await?;
        Ok(DeviceInfo { backend: BackendKind::WebGPU, name: task.text(), index: 0, memory: 0, float64: false, atomic64: false })
    }

    pub fn open(_: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        Blocking::wait(Self::open_async(options))
    }

    /// As [`WebGPUBackend::open`], for programs that cannot wait.
    pub async fn open_async(options: DeviceOptions) -> Result<Self> {
        let info = Self::find().await?;
        let task = Task::new(glue::open());
        task.end().await?;
        let queue = Object::new(task.value());
        let (room, buffers) = (glue::limit(queue.number, 0) as u64, glue::limit(queue.number, 1) as u32);
        Ok(Self { info, target: Writer::target(buffers), engines: options.engines, precompiled: options.precompiled, room, queue: Arc::new(queue) })
    }

    /// The shape of the groups for a grid: neighbours should work on the same part of
    /// it, and few invocations lie beyond its end. Every browser runs groups of 256, and 64 along z.
    const fn group(size: [u32; 3]) -> [u32; 3] {
        let [x, y, z] = size;
        match size {
            _ if x >= 8 && y >= 8 && z >= 4 => [8, 8, 4],
            _ if x >= 16 && y >= 16 => [16, 16, 1],
            _ if x >= y && x >= z => [256, 1, 1],
            _ if y >= z => [1, 256, 1],
            _ => [1, 1, 64],
        }
    }

    /// The pieces that an axis of `length` invocations is run in: where each begins,
    /// and how long it is.
    fn pieces(length: u32, group: u32) -> impl Iterator<Item = (u32, u32)> + Clone {
        let piece = Self::GROUPS * group;
        (0..length).step_by(piece as usize).map(move |start| (start, (length - start).min(piece)))
    }
}

impl Backend for WebGPUBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        if bytes > self.room {
            return Err(Error::OutOfMemory(format!("the browser gives no buffer of {bytes} bytes, but {} at most", self.room)));
        }
        let buffer = Object::new(glue::buffer(self.queue.number()?, bytes.max(1) as f64));
        Ok(Arc::new(WebGPUMemory { buffer, bytes, _queue: self.queue.clone() }))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        let buffers = kernel.parameters.iter().filter(|parameter| matches!(parameter, Parameter::Buffer { .. })).count() as u32;
        let mut refusals = Vec::new();
        let program = WebGPUProgram { kernel, own: None, jit: self.engines.jit, variants: Mutex::default(), queue: self.queue.clone() };
        if self.engines.precompiled {
            let fingerprint = Format::WGSL.fingerprint(&program.kernel);
            match self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint)) {
                Some(Code::Bytes(source)) => {
                    return Ok(Arc::new(WebGPUProgram { own: Some(String::from_utf8_lossy(source).into_owned()), ..program }));
                }
                Some(Code::Row(_)) => refusals.push("what came with the program is for processors".to_owned()),
                None => refusals.push(format!("it was not compiled with the program (fingerprint {fingerprint})")),
            }
        }
        if !self.engines.jit {
            refusals.push("the device may compile nothing while the program runs, and a GPU interprets nothing".to_owned());
            return Err(Error::Compile(refusals.join("; ")));
        }
        // What WGSL cannot say shows here. What the browser refuses shows when
        // something waits for the device.
        program.variant(&(0..buffers).collect::<Vec<_>>(), Self::group([1; 3]))?;
        Ok(Arc::new(program))
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, mut arguments: Arguments, size: [u32; 3]) -> Result<()> {
        let foreign = || Error::Invalid("the program is of another backend".to_owned());
        let program = program.as_any().downcast_ref::<WebGPUProgram>().ok_or_else(foreign)?;
        let queue = self.queue.number()?;
        let strides = program.kernel.parameters.iter().filter_map(|parameter| match parameter {
            Parameter::Buffer { stride, .. } => Some(*stride),
            Parameter::Value(_) => None,
        });
        // Each memory once, and for each buffer which one it lies in.
        let (mut bound, mut memories) = (Vec::new(), Vec::new());
        for (argument, stride) in arguments.buffers.iter().zip(strides) {
            let memory = WebGPUMemory::of(argument)?;
            let number = memory.buffer.number()?;
            let place = bound.iter().position(|other| *other == number).unwrap_or_else(|| {
                bound.push(number);
                bound.len() - 1
            });
            memories.push(place as u32);
            // (Kernels count in words where elements are whole words.)
            let unit = if stride.is_multiple_of(4) { 4 } else { 1 };
            if !argument.offset.is_multiple_of(unit) {
                return Err(Error::Invalid(format!("a buffer with elements of {stride} bytes begins at byte {}", argument.offset)));
            }
            let slot = arguments.slots.get_mut(argument.slot);
            *slot.ok_or_else(|| Error::Invalid("a buffer has no slot".to_owned()))? = argument.offset / unit;
        }
        let group = Self::group(size);
        let pipeline = program.variant(&memories, group)?;
        for (z, depth) in Self::pieces(size[2], group[2]) {
            for (y, height) in Self::pieces(size[1], group[1]) {
                for (x, width) in Self::pieces(size[0], group[0]) {
                    arguments.set_grid(size, [x, y, z]);
                    let slots = &arguments.slots;
                    let [across, down, deep] = [width.div_ceil(group[0]), height.div_ceil(group[1]), depth.div_ceil(group[2])];
                    let invocations = width as f64 * height as f64 * depth as f64;
                    // SAFETY: the script reads the numbers and the slots before it returns.
                    unsafe {
                        glue::dispatch(
                            queue,
                            pipeline,
                            bound.as_ptr(),
                            bound.len(),
                            slots.as_ptr().cast(),
                            size_of_val(slots.as_slice()),
                            across,
                            down,
                            deep,
                            invocations,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn wait(&self) -> Result<()> {
        Blocking::wait(self.wait_async())
    }

    fn wait_async(&self) -> Later<'_, ()> {
        Box::pin(async {
            let task = Task::new(glue::finish(self.queue.number()?));
            task.end().await
        })
    }

    unsafe fn presenter(&self, window: Window, _: bool) -> Result<Box<dyn Presenter>> {
        match window {
            // (A browser shows pictures at the pace of the screen in any case.)
            Window::Canvas { number } => Ok(Box::new(WebGPUPresenter { canvas: number, queue: self.queue.clone() })),
            other => Err(Error::Unavailable(format!("WebGPU reaches no window such as {other:?}"))),
        }
    }
}

/// A buffer of a browser.
struct WebGPUMemory {
    // (Dropped before the device.)
    buffer: Object,
    bytes: u64,
    _queue: Arc<Object>,
}

impl WebGPUMemory {
    fn of(argument: &BufferArgument) -> Result<&Self> {
        let memory = argument.memory.as_any().downcast_ref::<Self>();
        memory.ok_or_else(|| Error::Invalid("a buffer is of another backend".to_owned()))
    }

    fn check(&self, offset: u64, count: usize) -> Result<()> {
        match offset.checked_add(count as u64).is_some_and(|end| end <= self.bytes) {
            true => Ok(()),
            false => Err(Error::Invalid(format!("{count} bytes at {offset} are outside of the memory"))),
        }
    }
}

impl Memory for WebGPUMemory {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        Blocking::wait(self.read_async(offset, data))
    }

    fn read_async<'a>(&'a self, offset: u64, data: &'a mut [u8]) -> Later<'a, ()> {
        Box::pin(async move {
            self.check(offset, data.len())?;
            // (WebGPU maps no empty range.)
            if data.is_empty() {
                return Ok(());
            }
            let task = Task::new(glue::buffer_read(self.buffer.number()?, offset as f64, data.len()));
            task.end().await?;
            task.take(data);
            Ok(())
        })
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.check(offset, data.len())?;
        // SAFETY: the script copies the bytes before it returns.
        unsafe { glue::buffer_write(self.buffer.number()?, offset as f64, data.as_ptr(), data.len()) };
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The pipeline of a kernel for one way to bind its buffers and one shape of groups.
struct Variant {
    /// The memory of each buffer ([`Writer::write_shared`]).
    memories: Vec<u32>,
    group: [u32; 3],
    pipeline: Object,
}

/// A kernel as a browser runs it.
struct WebGPUProgram {
    kernel: Kernel,
    /// The module that was compiled with the program, for buffers that each have
    /// memory of their own.
    own: Option<String>,
    /// Whether modules for other buffers may be written now.
    jit: bool,
    variants: Mutex<Vec<Variant>>,
    queue: Arc<Object>,
}

impl WebGPUProgram {
    /// The number of a pipeline, which is made when it is first asked for.
    fn variant(&self, memories: &[u32], group: [u32; 3]) -> Result<u32> {
        let mut variants = self.variants.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(variant) = variants.iter().find(|variant| variant.group == group && variant.memories == memories) {
            return variant.pipeline.number();
        }
        let apart = memories.iter().zip(0..).all(|(memory, number)| *memory == number);
        let written;
        let source = match &self.own {
            Some(source) if apart => source,
            _ if self.jit => {
                written = Writer::write_shared(&self.kernel, memories)?;
                &written
            }
            _ => return Err(Error::Compile("it was compiled with the program for buffers that share no memory".to_owned())),
        };
        let writable = Writer::writable(&self.kernel, memories);
        let bytes = self.kernel.slots().1.next_multiple_of(2) * 8;
        let [width, height, depth] = group;
        // SAFETY: the script reads the source and the flags before it returns.
        let pipeline =
            unsafe { glue::pipeline(self.queue.number()?, source.as_ptr(), source.len(), writable.as_ptr(), writable.len(), bytes, width, height, depth) };
        variants.push(Variant { memories: memories.to_vec(), group, pipeline: Object::new(pipeline) });
        Ok(pipeline)
    }
}

impl Program for WebGPUProgram {
    fn engine(&self) -> Engine {
        if self.own.is_some() { Engine::Precompiled } else { Engine::JIT }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Shows pictures in a canvas.
#[derive(Debug)]
struct WebGPUPresenter {
    canvas: u32,
    queue: Arc<Object>,
}

impl Presenter for WebGPUPresenter {
    fn prepare(&mut self, size: [u32; 2]) -> Result<Screen> {
        let mut size = size;
        // SAFETY: the script reads and writes the two numbers.
        let found = unsafe { glue::canvas_prepare(self.queue.number()?, self.canvas, size.as_mut_ptr()) };
        match found {
            0 => Err(Error::Invalid(format!("{} is the number of no canvas that WebGPU can draw to", self.canvas))),
            _ => Ok(Screen { size, order: PixelOrder::RGBA }),
        }
    }

    unsafe fn show(&mut self, pixels: BufferArgument, size: [u32; 2]) -> Result<()> {
        let memory = WebGPUMemory::of(&pixels)?;
        glue::canvas_show(self.queue.number()?, self.canvas, memory.buffer.number()?, pixels.offset as f64, size[0], size[1]);
        Ok(())
    }
}
