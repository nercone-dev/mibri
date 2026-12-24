use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::device::WeakDevice;
use crate::error::{Error, Result};
use crate::ir::{
    Access, BinaryOp, Builder, Builtin, CompareOp, HandleKind, Kernel, Op, Parameter, Scalar, Stage, Statement, Target,
};
use crate::kernel::{Element, FragmentInput, Handle, KernelType, TextureParameter};
use crate::texture::{Sampler, SamplerStorage, Texture, TextureStorage};
use std::any::TypeId;
use std::fmt::{self, Write};
use std::sync::Arc;

/// What makes two kernels the same program: their body, where they are written
/// and the constants they were built with.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramKey {
    pub(crate) body: TypeId,
    pub(crate) location: &'static str,
    pub(crate) constants: String,
    pub(crate) workgroup: [u32; 3],
}

/// The size of a workgroup: a number or one per axis.
pub trait WorkgroupSize {
    fn size(self) -> [u32; 3];
}

impl WorkgroupSize for u32 {
    fn size(self) -> [u32; 3] {
        [self, 1, 1]
    }
}

impl WorkgroupSize for [u32; 1] {
    fn size(self) -> [u32; 3] {
        [self[0], 1, 1]
    }
}

impl WorkgroupSize for [u32; 2] {
    fn size(self) -> [u32; 3] {
        [self[0], self[1], 1]
    }
}

impl WorkgroupSize for [u32; 3] {
    fn size(self) -> [u32; 3] {
        self
    }
}

/// One argument, as it goes into the argument block.
#[derive(Clone)]
enum Value {
    Buffer { address: u64, length: u32, element: u32, access: Access },
    Data { bytes: Vec<u8>, align: u32 },
    Handle { bits: u64, kind: HandleKind },
}

/// A kernel or shader together with its arguments, ready to be dispatched or
/// drawn with. Functions marked `#[kernel]`, `#[vertex]` and `#[fragment]`
/// give one; it can also be put together by hand.
#[derive(Clone)]
pub struct Invocation {
    pub(crate) stage: Stage,
    pub(crate) name: &'static str,
    pub(crate) key: ProgramKey,
    values: Vec<Value>,
    pub(crate) resources: Vec<(Resource, Access)>,
    devices: Vec<WeakDevice>,
    body: Arc<dyn Fn() + Send + Sync>,
    error: Option<String>,
}

impl fmt::Debug for Invocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Invocation").field("name", &self.name).field("key", &self.key).finish_non_exhaustive()
    }
}

impl Invocation {
    /// `location` says where the kernel is written. It must differ between
    /// kernels whose bodies have the same type but do different things, as
    /// function pointers can: compiled programs are found by it.
    pub fn new(stage: Stage, name: &'static str, location: &'static str) -> Self {
        let workgroup = if stage == Stage::Compute { [64, 1, 1] } else { [1; 3] };
        Self {
            stage,
            name,
            key: ProgramKey { body: TypeId::of::<()>(), location, constants: String::new(), workgroup },
            values: Vec::new(),
            resources: Vec::new(),
            devices: Vec::new(),
            body: Arc::new(|| ()),
            error: None,
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Sets the size of a workgroup; 64 in a row otherwise.
    pub fn workgroup(&mut self, size: impl WorkgroupSize) {
        self.key.workgroup = size.size();
    }

    /// Names a value the body depends on. Bodies built with different
    /// constants are different programs. Values with the same `Debug` text
    /// count as the same constant.
    pub fn constant(&mut self, value: &dyn fmt::Debug) {
        // Writing to a string cannot fail.
        let _ = write!(self.key.constants, "{value:?};");
    }

    /// The function that describes the kernel in the kernel language. It must
    /// take its parameters in the order the arguments were given.
    pub fn body<F: Fn() + Send + Sync + 'static>(&mut self, body: F) {
        self.key.body = TypeId::of::<F>();
        self.body = Arc::new(body);
    }

    pub fn buffer<T: Element>(&mut self, buffer: &Buffer<T>, access: Access) {
        self.values.push(Value::Buffer {
            address: buffer.memory.address() + buffer.offset,
            length: buffer.length.try_into().unwrap_or(u32::MAX),
            element: size_of::<T>() as u32,
            access,
        });
        self.uses(buffer, access);
    }

    pub fn data<T: KernelType + bytemuck::Pod>(&mut self, value: &T) {
        self.values.push(Value::Data { bytes: bytemuck::bytes_of(value).to_vec(), align: align_of::<T>() as u32 });
    }

    pub fn texture<T: TextureParameter>(&mut self, texture: &Texture) {
        match texture.handle::<T>() {
            Ok(handle) => {
                self.values.push(Value::Handle { bits: bytemuck::cast::<Handle<T>, u64>(handle), kind: T::KIND })
            }
            Err(error) => self.fail(error.to_string()),
        }
        let access = if T::KIND == HandleKind::Storage { Access::ReadWrite } else { Access::Read };
        self.uses_texture(texture, access);
    }

    pub fn sampler(&mut self, sampler: &Sampler) {
        self.values.push(Value::Handle { bits: bytemuck::cast(sampler.handle()), kind: HandleKind::Sampler });
        self.uses_sampler(sampler);
    }

    /// Takes memory that is not a [`Buffer`]: `length` elements from the start.
    pub(crate) fn memory<T: Element>(&mut self, memory: &Arc<dyn Allocation>, length: u32, access: Access) {
        self.memory_at::<T>(memory, 0, length, access);
    }

    /// The same from a byte offset on.
    pub(crate) fn memory_at<T: Element>(
        &mut self,
        memory: &Arc<dyn Allocation>,
        offset: u64,
        length: u32,
        access: Access,
    ) {
        let element = size_of::<T>() as u32;
        self.values.push(Value::Buffer { address: memory.address() + offset, length, element, access });
        let range = Some((offset, offset + length as u64 * size_of::<T>() as u64));
        self.resources.push((Resource::Memory { memory: memory.clone(), range }, access));
    }

    /// Takes the arguments of another program after the own ones, for a body
    /// that describes that program as a part of itself.
    pub(crate) fn include(&mut self, other: &Self) {
        self.values.extend(other.values.iter().cloned());
        self.resources.extend(other.resources.iter().cloned());
        self.devices.extend(other.devices.iter().cloned());
        self.constant(&other.key);
    }

    /// Says that the kernel reaches a buffer through a pointer, which keeps it
    /// alive and orders the work on it.
    pub fn uses<T: Element>(&mut self, buffer: &Buffer<T>, access: Access) {
        let range = Some((buffer.offset, buffer.offset + buffer.size()));
        self.resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, access));
        self.devices.push(buffer.device.downgrade());
    }

    /// Says that the kernel reaches a texture through a handle in a buffer.
    pub fn uses_texture(&mut self, texture: &Texture, access: Access) {
        match &texture.memory.storage {
            TextureStorage::Object(_) => self.resources.push((Resource::Texture(texture.memory.clone()), access)),
            TextureStorage::Memory { texels, descriptor } => {
                self.resources.push((Resource::Memory { memory: texels.clone(), range: None }, access));
                self.resources.push((Resource::Memory { memory: descriptor.clone(), range: None }, Access::Read));
            }
        }
        self.devices.push(texture.device.downgrade());
    }

    /// Says that the kernel reaches a sampler through a handle in a buffer.
    pub fn uses_sampler(&mut self, sampler: &Sampler) {
        self.resources.push(match &sampler.storage {
            SamplerStorage::Memory(memory) => (Resource::Memory { memory: memory.clone(), range: None }, Access::Read),
            storage => (Resource::Sampler(storage.clone()), Access::Read),
        });
        self.devices.push(sampler.device.downgrade());
    }

    fn fail(&mut self, message: String) {
        self.error.get_or_insert(format!("{}: {message}", self.name));
    }

    /// Checks the arguments for a device.
    pub(crate) fn check(&self, device: &crate::Device, stage: Stage) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(Error::Invalid(error.clone()));
        }
        if self.stage != stage {
            return Err(Error::Invalid(format!("{} is a {:?} program, not a {stage:?} one", self.name, self.stage)));
        }
        if self.devices.iter().any(|d| !d.is(device)) {
            return Err(Error::Invalid(format!("an argument of {} belongs to another device", self.name)));
        }
        Ok(())
    }

    /// Runs the body as part of a kernel that is already being built.
    pub(crate) fn describe(&self) {
        (self.body)();
    }

    /// The kernel for a target.
    pub fn build(&self, target: &Target) -> Result<Kernel> {
        Builder::build(self.name, self.stage, self.key.workgroup, target, || {
            Builder::with(Builder::open);
            self.describe();
            Self::start_depth();
            Builder::with(|b| {
                let body = b.close();
                if self.stage == Stage::Compute {
                    Self::guard(b, body);
                } else {
                    body.into_iter().for_each(|s| b.push(s));
                }
            });
        })
        .map_err(Error::Kernel)
    }

    /// Lets the depth a fragment shader may set start as the interpolated one.
    fn start_depth() {
        let Some(id) = Builder::with(|b| b.interface().depth) else { return };
        let body = Builder::with(Builder::close);
        Builder::with(Builder::open);
        let value = FragmentInput::position().z().id();
        Builder::with(|b| {
            b.push(Statement::StoreLocal { id, index: None, value });
            body.into_iter().for_each(|s| b.push(s));
        });
    }

    /// Leaves out the invocations of the last workgroups that nobody asked
    /// for. Kernels that work together are only dispatched in whole groups.
    fn guard(b: &mut Builder, body: Vec<Statement>) {
        let is_collective = |s: &Statement| {
            matches!(s, Statement::Barrier | Statement::TileZero(_) | Statement::TileMultiply { .. })
                || matches!(s, Statement::Let(_, Op::Subgroup(..) | Op::Shuffle(..) | Op::Any(_) | Op::All(_)))
        };
        let workgroup = b.kernel().workgroup;
        // Decided here, for the kernel and those who dispatch it: later the
        // operation may turn out to be unused.
        let collective = !b.kernel().shared.is_empty() || body.iter().any(|s| s.contains(&is_collective));
        b.set_collective(collective);
        if collective || workgroup == [1; 3] {
            body.into_iter().for_each(|s| b.push(s));
            return;
        }
        let mut inside = None;
        for axis in (0..3u8).filter(|axis| workgroup[*axis as usize] > 1) {
            let size = b.emit(Scalar::U32, Op::Argument(axis as u32 * 4));
            let group = b.group_id(axis);
            let local = b.emit(Scalar::U32, Op::Builtin(Builtin::LocalID(axis)));
            let width = b.u32(workgroup[axis as usize]);
            let first = b.binary(BinaryOp::Mul, group, width);
            let id = b.binary(BinaryOp::Add, first, local);
            let below = b.compare(CompareOp::Lt, id, size);
            inside = Some(match inside {
                Some(inside) => b.binary(BinaryOp::And, inside, below),
                None => below,
            });
        }
        match inside {
            Some(condition) => b.push(Statement::If { condition, then: body, otherwise: Vec::new() }),
            None => body.into_iter().for_each(|s| b.push(s)),
        }
    }

    /// Appends the arguments to a block, as [`Builder`] lays out parameters.
    pub(crate) fn encode(&self, block: &mut Vec<u8>) {
        fn align(block: &mut Vec<u8>, to: usize) {
            block.resize(block.len().next_multiple_of(to), 0);
        }
        for value in &self.values {
            match value {
                Value::Buffer { address, length, .. } => {
                    align(block, 8);
                    block.extend(address.to_ne_bytes());
                    block.extend(length.to_ne_bytes());
                    block.extend([0; 4]);
                }
                Value::Data { bytes, align: to } => {
                    align(block, *to as usize);
                    block.extend(bytes);
                }
                Value::Handle { bits, .. } => {
                    align(block, 8);
                    block.extend(bits.to_ne_bytes());
                }
            }
        }
    }

    /// Checks that the arguments are the ones a compiled kernel takes.
    pub(crate) fn check_parameters(&self, parameters: &[Parameter]) -> Result<()> {
        let mut end = Kernel::HEADER;
        let mut given = Vec::with_capacity(self.values.len());
        for value in &self.values {
            let mut reserve = |size: u32, align: u32| {
                let offset = end.next_multiple_of(align);
                end = offset + size;
                offset
            };
            given.push(match value {
                Value::Buffer { element, access, .. } => {
                    Parameter::Buffer { offset: reserve(16, 8), element: *element, access: *access }
                }
                Value::Data { bytes, align } => {
                    let size = bytes.len() as u32;
                    Parameter::Data { offset: reserve(size, *align), size }
                }
                Value::Handle { kind, .. } => Parameter::Handle { offset: reserve(8, 8), kind: *kind },
            });
        }
        if given != parameters {
            return Err(Error::Invalid(format!(
                "{}: its body takes other parameters than it was given arguments",
                self.name
            )));
        }
        Ok(())
    }

    /// The whole argument block for a dispatch of this many invocations.
    /// `size` is `None` if the device reads it from memory, and `first` the
    /// workgroup it starts with.
    pub(crate) fn arguments(&self, size: Option<[u32; 3]>, first: [u32; 3]) -> Vec<u8> {
        let mut block = Vec::with_capacity(128);
        let [x, y, z] = size.unwrap_or([u32::MAX; 3]);
        for value in [x, y, z, size.is_none() as u32, first[0], first[1], first[2], 0] {
            block.extend(value.to_ne_bytes());
        }
        self.encode(&mut block);
        block.resize(block.len().next_multiple_of(16), 0);
        block
    }
}
