//! Kernels with their arguments.

mod arguments;

use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::device::{Device, WeakDevice};
use crate::error::{Error, Result};
use crate::ir::{
    Access, BinaryOp, Builder, Builtin, CompareOp, HandleKind, Kernel, Op, Parameter, Scalar, Stage, Statement, Target,
};
use crate::kernel::{Element, FragmentInput, Handle, KernelType, TextureParameter};
use crate::texture::{Sampler, SamplerStorage, Texture, TextureStorage};
pub use arguments::Arguments;
use std::any::TypeId;
use std::fmt::{self, Write};
use std::sync::Arc;

/// What makes two kernels the same program: their body, where they are written
/// and the constants they were built with.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProgramKey {
    pub(crate) body: TypeId,
    pub(crate) location: &'static str,
    pub(crate) constants: String,
    pub(crate) workgroup: [u32; 3],
}

/// The size of a workgroup: a number or one per axis.
pub trait WorkgroupSize {
    /// Invocations per axis.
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

/// Bodies without captures live in the program itself. Only a closure
/// carrying specialization constants needs shared ownership.
#[derive(Clone)]
enum Body {
    Static(&'static (dyn Fn() + Send + Sync)),
    Shared(Arc<dyn Fn() + Send + Sync>),
}

/// A kernel or shader together with its arguments, ready to be dispatched or
/// drawn with. Functions marked `#[kernel]`, `#[vertex]` and `#[fragment]`
/// give one; it can also be put together by hand.
#[derive(Clone)]
pub struct Invocation {
    pub(crate) stage: Stage,
    pub(crate) name: &'static str,
    pub(crate) key: ProgramKey,
    /// The argument block, whose header is filled in when it is used.
    block: Arguments,
    /// What lies in the block.
    parameters: Vec<Parameter>,
    pub(crate) resources: Vec<(Resource, Access)>,
    /// The device of the arguments, and whether another one is among them.
    device: Option<WeakDevice>,
    is_mixed: bool,
    body: Body,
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
        Self::with_arguments(stage, name, location, 4, 0)
    }

    /// The macros know how many parameters and slices are in the
    /// signature. Handles and custom arguments can bind more resources.
    #[doc(hidden)]
    pub fn with_arguments(
        stage: Stage,
        name: &'static str,
        location: &'static str,
        parameters: usize,
        buffers: usize,
    ) -> Self {
        let workgroup = if stage == Stage::Compute { [64, 1, 1] } else { [1; 3] };
        Self {
            stage,
            name,
            key: ProgramKey { body: TypeId::of::<()>(), location, constants: String::new(), workgroup },
            block: Arguments::new(parameters),
            parameters: Vec::with_capacity(parameters),
            resources: Vec::with_capacity(buffers),
            device: None,
            is_mixed: false,
            body: Body::Static(&|| ()),
            error: None,
        }
    }

    /// The name of the function that the kernel is written as.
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
        // With its length, so that no text can look like those of two constants.
        // (Writing to a string cannot fail.)
        let start = self.key.constants.len();
        let _ = write!(self.key.constants, "{value:?}");
        let length = self.key.constants.len() - start;
        let _ = write!(self.key.constants, ";{length};");
    }

    /// The function that describes the kernel in the kernel language. It must
    /// take its parameters in the order the arguments were given.
    pub fn body<F: Fn() + Send + Sync + 'static>(&mut self, body: F) {
        self.key.body = TypeId::of::<F>();
        self.body = Body::Shared(Arc::new(body));
    }

    /// Like [`body`](Self::body), for the macros when nothing is captured.
    #[doc(hidden)]
    pub fn static_body<F: Fn() + Send + Sync + 'static>(&mut self, body: &'static F) {
        self.key.body = TypeId::of::<F>();
        self.body = Body::Static(body);
    }

    /// Adds a parameter behind the others, whatever its offset is.
    fn argument(&mut self, parameter: Parameter, bytes: &[u8]) {
        let end = self.parameters.last().map_or(Kernel::HEADER, |last| last.offset() + last.size());
        let parameter = parameter.after(end);
        self.block.write(parameter, bytes);
        self.parameters.push(parameter);
    }

    fn elements<T: Element>(&mut self, address: u64, length: u32, access: Access) {
        let (element, align) = (size_of::<T>() as u32, T::ALIGN);
        let mut bytes = [0; 12];
        bytes[..8].copy_from_slice(&address.to_ne_bytes());
        bytes[8..].copy_from_slice(&length.to_ne_bytes());
        self.argument(Parameter::Buffer { offset: 0, element, align, access }, &bytes);
    }

    fn handle(&mut self, bits: u64, kind: HandleKind) {
        self.argument(Parameter::Handle { offset: 0, kind }, &bits.to_ne_bytes());
    }

    /// Adds a buffer as the next argument, for a parameter that the kernel uses as `access` says.
    pub fn buffer<T: Element>(&mut self, buffer: &Buffer<T>, access: Access) {
        let length = buffer.length.try_into().unwrap_or(u32::MAX);
        self.elements::<T>(buffer.pointer().address(), length, access);
        self.uses(buffer, access);
    }

    /// Adds a value as the next argument.
    pub fn data<T: KernelType + bytemuck::Pod>(&mut self, value: &T) {
        let (size, align) = (size_of::<T>() as u32, T::ALIGN);
        self.argument(Parameter::Data { offset: 0, size, align }, bytemuck::bytes_of(value));
    }

    /// Adds a texture as the next argument.
    pub fn texture<T: TextureParameter>(&mut self, texture: &Texture) {
        match texture.handle::<T>() {
            Ok(handle) => self.handle(bytemuck::cast::<Handle<T>, u64>(handle), T::KIND),
            Err(error) => self.fail(error.to_string()),
        }
        let access = if T::KIND == HandleKind::Storage { Access::ReadWrite } else { Access::Read };
        self.uses_texture(texture, access);
    }

    /// Adds a sampler as the next argument.
    pub fn sampler(&mut self, sampler: &Sampler) {
        self.handle(bytemuck::cast(sampler.handle()), HandleKind::Sampler);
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
        self.elements::<T>(memory.address() + offset, length, access);
        let range = Some((offset, offset + length as u64 * size_of::<T>() as u64));
        self.resources.push((Resource::Memory { memory: memory.clone(), range }, access));
    }

    /// Takes the arguments of another program after the own ones, for a body
    /// that describes that program as a part of itself.
    pub(crate) fn include(&mut self, other: &Self) {
        for parameter in &other.parameters {
            let start = parameter.offset() as usize;
            self.argument(*parameter, &other.block[start..start + parameter.size() as usize]);
        }
        self.resources.extend(other.resources.iter().cloned());
        self.is_mixed |= other.is_mixed;
        match (&self.device, &other.device) {
            (Some(own), Some(device)) => self.is_mixed |= !own.is_same(device),
            (None, Some(device)) => self.device = Some(device.clone()),
            (_, None) => {}
        }
        self.constant(&other.key);
    }

    /// The same for a body that finds the arguments in memory: only the
    /// program becomes a part of this one.
    pub(crate) fn include_program(&mut self, other: &Self) {
        self.constant(&(&other.key, &other.parameters));
    }

    pub(crate) fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// The argument block, whose header holds nothing yet, as whole vectors.
    pub(crate) fn block(&self) -> &[[u32; 4]] {
        self.block.vectors()
    }

    /// Says that the kernel reaches a buffer through a pointer, which keeps it
    /// alive and orders the work on it.
    pub fn uses<T: Element>(&mut self, buffer: &Buffer<T>, access: Access) {
        let range = Some((buffer.offset, buffer.offset + buffer.size()));
        self.resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, access));
        self.belongs(&buffer.device);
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
        self.belongs(&texture.device);
    }

    /// Says that the kernel reaches a sampler through a handle in a buffer.
    pub fn uses_sampler(&mut self, sampler: &Sampler) {
        self.resources.push(match &sampler.storage {
            SamplerStorage::Memory(memory) => (Resource::Memory { memory: memory.clone(), range: None }, Access::Read),
            storage => (Resource::Sampler(storage.clone()), Access::Read),
        });
        self.belongs(&sampler.device);
    }

    /// Notes the device of an argument.
    fn belongs(&mut self, device: &Device) {
        match &self.device {
            Some(own) => self.is_mixed |= !own.is(device),
            None => self.device = Some(device.downgrade()),
        }
    }

    /// Whether this is the same program as another one, with arguments of the
    /// same kinds: what was checked for one holds for the other.
    pub(crate) fn is_like(&self, other: &Self) -> bool {
        self.key == other.key && self.parameters == other.parameters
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
        if self.is_mixed || self.device.as_ref().is_some_and(|own| !own.is(device)) {
            return Err(Error::Invalid(format!("an argument of {} belongs to another device", self.name)));
        }
        Ok(())
    }

    /// Runs the body as part of a kernel that is already being built.
    pub(crate) fn describe(&self) {
        match &self.body {
            Body::Static(body) => body(),
            Body::Shared(body) => body(),
        }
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
                    // What a shader gives is read at its end.
                    let body = b.contain_exits(body);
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

    /// Checks that the arguments are the ones a compiled kernel takes.
    pub(crate) fn check_parameters(&self, parameters: &[Parameter]) -> Result<()> {
        if self.parameters != parameters {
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
    pub(crate) fn arguments(&mut self, size: Option<[u32; 3]>, first: [u32; 3]) -> &mut Arguments {
        self.block.header(size, first);
        &mut self.block
    }
}
