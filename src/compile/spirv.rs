//! SPIR-V for Vulkan, written word by word.

mod control;
pub mod grammar;
mod interface;
mod memory;
mod operations;
mod textures;
mod tiles;
mod types;

use crate::ir::*;
use grammar::{Capability, Decoration, ExecutionMode, GlslStd450Op as GLOp, Op as Code, StorageClass};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// What the driver allows modules to use.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SPIRVOptions {
    /// Largest argument block that is given as push constants; the address of
    /// a larger one is.
    pub push_constants: u32,
    /// Lanes of a subgroup.
    pub lanes: u32,
    pub float16: bool,
    /// Whether `OpFmaKHR` exists for `f16`, `f32` and `f64`.
    pub fma: [bool; 3],
    /// Whether infinity, NaN and the sign of zero can be asked to be kept, for
    /// `f16`, `f32` and `f64`.
    pub special_values: [bool; 3],
    /// Whether rounding to even can be asked for in `f16`, `f32` and `f64`.
    pub rounding: [bool; 3],
    /// Whether numbers without full precision can be asked to be kept, for
    /// `f16`, `f32` and `f64`.
    pub subnormals: [bool; 3],
    /// Whether rounding and subnormals may differ between the types.
    pub independent_floats: bool,
    pub maximal_reconvergence: bool,
    /// The version of the modules: 5 for 1.5, or 6 for 1.6. What 1.6 made a part
    /// of itself is an extension before.
    pub minor_version: u32,
    /// Whether there are instructions for products of packed bytes.
    pub dot_products: bool,
    /// Whether `f32` in shared memory can be loaded, stored, exchanged and
    /// added to atomically. Without it such arrays hold bits.
    pub shared_float_atomics: bool,
}

/// The number of something in a module.
type ID = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Scalar(Scalar),
    /// An integer with a sign, which only the elements of matrices have.
    Signed(Scalar),
    Vector(Scalar, u32),
    /// Elements, their number and, for memory with a layout, their size.
    Array(ID, u32, u32),
    /// Of descriptors.
    RuntimeArray(ID),
    /// Elements in memory and their size.
    Elements(ID, u32),
    Struct(ID),
    /// Two words, as wide products give them.
    WordPair,
    Pointer(StorageClass, ID),
    Image(TextureShape),
    StorageImage,
    SampledImage(TextureShape),
    Sampler,
    Matrix(Scalar, u32, u32, u32),
}

/// Writes one kernel or shader.
///
/// Integers have no sign in their type: operations say how they see them.
/// Halves are held as `f32` if the device cannot compute with them.
pub struct SPIRVWriter<'a> {
    kernel: &'a Kernel,
    options: &'a SPIRVOptions,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<&'static str>,
    modes: Vec<(ExecutionMode, Vec<u32>)>,
    decorations: Vec<u32>,
    globals: Vec<u32>,
    /// Variables at the start of the function.
    variables: Vec<u32>,
    code: Vec<u32>,
    next: ID,
    library: ID,
    entry: ID,
    interface: Vec<ID>,
    types: HashMap<TypeKey, ID>,
    constants: HashMap<(Scalar, u64), ID>,
    builtins: BTreeMap<u32, ID>,
    images: HashMap<TypeKey, ID>,
    values: Vec<Option<ID>>,
    locals: Vec<ID>,
    /// The zero of each type.
    nulls: HashMap<ID, ID>,
    shared: Vec<(Scalar, ID)>,
    tiles: Vec<ID>,
    parameters: Vec<Option<ID>>,
    /// The push constants, or the address of the argument block in them.
    arguments: Arguments,
    /// The positions in the workgroup, if they follow from the subgroup.
    local_index: Option<ID>,
    loops: Vec<(ID, ID)>,
    outputs: Vec<(LocalID, Scalar, ID)>,
}

#[derive(Clone, Copy)]
enum Arguments {
    Words(ID),
    Address(ID),
}

impl<'a> SPIRVWriter<'a> {
    /// The name every program's entry point has.
    pub const ENTRY: &'static str = "main";

    /// Where textures, samplers and storage textures are in the only
    /// descriptor set.
    pub const TEXTURES: u32 = 0;

    pub const SAMPLERS: u32 = 1;

    pub const STORAGE: u32 = 2;

    /// What the addresses and strides of tiles are multiples of, in bytes.
    pub const TILE_ALIGNMENT: u32 = 16;

    pub fn write(kernel: &'a Kernel, options: &'a SPIRVOptions) -> Vec<u32> {
        let mut writer = Self {
            kernel,
            options,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            modes: Vec::new(),
            decorations: Vec::new(),
            globals: Vec::new(),
            variables: Vec::new(),
            code: Vec::new(),
            next: 3,
            library: 1,
            entry: 2,
            interface: Vec::new(),
            types: HashMap::new(),
            constants: HashMap::new(),
            builtins: BTreeMap::new(),
            images: HashMap::new(),
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            nulls: HashMap::new(),
            shared: Vec::new(),
            tiles: Vec::new(),
            parameters: vec![None; kernel.parameters.len()],
            arguments: Arguments::Words(0),
            local_index: None,
            loops: Vec::new(),
            outputs: Vec::new(),
        };
        writer.function();
        writer.module()
    }

    /// Whether lanes work together or ask who they are.
    pub fn uses_subgroups(kernel: &Kernel) -> bool {
        !kernel.tiles.is_empty()
            || kernel.uses(&|op| {
                matches!(
                    op,
                    Op::Subgroup(..)
                        | Op::Shuffle(..)
                        | Op::Any(_)
                        | Op::All(_)
                        | Op::Builtin(
                            Builtin::Lane | Builtin::SubgroupID | Builtin::SubgroupCount | Builtin::SubgroupSize
                        )
                )
            })
    }

    /// Whether a workgroup is made of whole subgroups that work together.
    pub fn has_full_subgroups(kernel: &Kernel, lanes: u32) -> bool {
        Self::uses_subgroups(kernel) && kernel.workgroup.iter().product::<u32>().is_multiple_of(lanes)
    }

    fn module(mut self) -> Vec<u32> {
        let kernel = self.kernel;
        self.capability(Capability::Shader);
        self.capability(Capability::PhysicalStorageBufferAddresses);
        if self.vulkan_memory() {
            self.capability(Capability::VulkanMemoryModel);
        }
        let mut out =
            vec![grammar::Module::MAGIC_NUMBER, 0x0001_0000 | self.options.minor_version << 8, 0, self.next, 0];
        for capability in &self.capabilities {
            Self::instruction(&mut out, Code::Capability, &[*capability]);
        }
        for extension in &self.extensions {
            Self::instruction(&mut out, Code::Extension, &Self::text(extension));
        }
        let mut library = vec![self.library];
        library.extend(Self::text("GLSL.std.450"));
        Self::instruction(&mut out, Code::ExtInstImport, &library);
        let memory =
            if self.vulkan_memory() { grammar::MemoryModel::Vulkan } else { grammar::MemoryModel::GLSL450 } as u32;
        let physical = grammar::AddressingModel::PhysicalStorageBuffer64 as u32;
        Self::instruction(&mut out, Code::MemoryModel, &[physical, memory]);
        let model = match kernel.stage {
            Stage::Compute => grammar::ExecutionModel::GLCompute,
            Stage::Vertex => grammar::ExecutionModel::Vertex,
            Stage::Fragment => grammar::ExecutionModel::Fragment,
        };
        let mut entry = vec![model as u32, self.entry];
        entry.extend(Self::text(Self::ENTRY));
        entry.extend(&self.interface);
        Self::instruction(&mut out, Code::EntryPoint, &entry);
        for (mode, operands) in &self.modes {
            let mut words = vec![self.entry, *mode as u32];
            words.extend(operands);
            Self::instruction(&mut out, Code::ExecutionMode, &words);
        }
        out.extend(&self.decorations);
        out.extend(&self.globals);
        out.extend(&self.code);
        out
    }

    fn instruction(out: &mut Vec<u32>, code: Code, operands: &[u32]) {
        out.push(((operands.len() as u32 + 1) << 16) | code as u32);
        out.extend(operands);
    }

    /// A string as words, with at least one zero at the end.
    fn text(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.resize((bytes.len() + 1).next_multiple_of(4), 0);
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }

    fn capability(&mut self, capability: Capability) {
        self.capabilities.insert(capability as u32);
    }

    /// Names the extension of something that is a part of version 1.6.
    fn before_1_6(&mut self, extension: &'static str) {
        if self.options.minor_version < 6 {
            self.extensions.insert(extension);
        }
    }

    fn id(&mut self) -> ID {
        self.next += 1;
        self.next - 1
    }

    fn decorate(&mut self, id: ID, decoration: Decoration, operands: &[u32]) {
        let mut words = vec![id, decoration as u32];
        words.extend(operands);
        Self::instruction(&mut self.decorations, Code::Decorate, &words);
    }

    fn decorate_member(&mut self, id: ID, member: u32, decoration: Decoration, operands: &[u32]) {
        let mut words = vec![id, member, decoration as u32];
        words.extend(operands);
        Self::instruction(&mut self.decorations, Code::MemberDecorate, &words);
    }

    /// An instruction without a result.
    fn act(&mut self, code: Code, operands: &[u32]) {
        Self::instruction(&mut self.code, code, operands);
    }

    fn global(&mut self, code: Code, ty: ID, operands: &[u32]) -> ID {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend(operands);
        Self::instruction(&mut self.globals, code, &words);
        id
    }

    fn result(&mut self, code: Code, ty: ID, operands: &[u32]) -> ID {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend(operands);
        self.act(code, &words);
        id
    }

    fn library_call(&mut self, op: GLOp, ty: ID, operands: &[u32]) -> ID {
        let mut words = vec![self.library, op as u32];
        words.extend(operands);
        self.result(Code::ExtInst, ty, &words)
    }

    fn variable(&mut self, ty: ID) -> ID {
        let class = StorageClass::Function;
        let pointer = self.pointer_type(class, ty);
        let id = self.id();
        Self::instruction(&mut self.variables, Code::Variable, &[pointer, id, class as u32]);
        id
    }

    fn function(&mut self) {
        let kernel = self.kernel;
        self.float_modes();
        self.declare_arguments();
        for index in 0..kernel.parameters.len() as u32 {
            if let Parameter::Buffer { offset, .. } = kernel.parameters[index as usize] {
                self.parameters[index as usize] = Some(self.argument(offset, Scalar::U64));
            }
        }
        for local in &kernel.locals {
            let mut ty = self.scalar_type(local.scalar);
            if let Some(length) = local.length {
                ty = self.type_id(TypeKey::Array(ty, length, 0));
            }
            let id = self.variable(ty);
            if local.length.is_none() {
                let zero = self.null(ty);
                self.act(Code::Store, &[id, zero]);
            }
            self.locals.push(id);
        }
        for (index, shared) in (0..).zip(&kernel.shared) {
            let scalar = if self.holds_bits(SharedID(index)) { Scalar::U32 } else { shared.scalar };
            let ty = self.scalar_type(scalar);
            let ty = self.type_id(TypeKey::Array(ty, shared.length, 0));
            let id = self.interface_variable(StorageClass::Workgroup, ty);
            self.shared.push((scalar, id));
        }
        for tile in &kernel.tiles {
            let ty = self.tile_type(tile);
            let id = self.variable(ty);
            self.tiles.push(id);
        }
        match kernel.stage {
            Stage::Compute => self.compute_interface(),
            Stage::Vertex => self.vertex_interface(),
            Stage::Fragment => self.fragment_interface(),
        }
        if self.block(&kernel.body) {
            self.give_outputs();
            self.act(Code::Return, &[]);
        }
        self.act(Code::FunctionEnd, &[]);
        // The start of the function goes before what was written so far.
        let void = self.type_id(TypeKey::Void);
        let signature = self.id();
        Self::instruction(&mut self.globals, Code::TypeFunction, &[signature, void]);
        let mut start = Vec::new();
        Self::instruction(&mut start, Code::Function, &[void, self.entry, 0, signature]);
        let label = self.id();
        Self::instruction(&mut start, Code::Label, &[label]);
        start.append(&mut self.variables);
        start.append(&mut self.code);
        self.code = start;
    }

    fn float_modes(&mut self) {
        let uses = |scalar: Scalar| {
            self.kernel.values.contains(&scalar) || self.kernel.locals.iter().any(|l| l.scalar == scalar)
        };
        let used = [uses(Scalar::F16) && self.options.float16, true, uses(Scalar::F64)];
        for (index, bits) in [16, 32, 64].into_iter().enumerate() {
            for (allowed, mode, capability) in [
                (
                    self.options.special_values,
                    ExecutionMode::SignedZeroInfNanPreserve,
                    Capability::SignedZeroInfNanPreserve,
                ),
                (self.options.rounding, ExecutionMode::RoundingModeRTE, Capability::RoundingModeRTE),
                (self.options.subnormals, ExecutionMode::DenormPreserve, Capability::DenormPreserve),
            ] {
                // Where the types have to agree, that includes unused ones.
                // Special values never have to.
                let needed = !self.options.independent_floats && mode != ExecutionMode::SignedZeroInfNanPreserve;
                if allowed[index] && (used[index] || needed) {
                    self.capability(capability);
                    self.modes.push((mode, vec![bits]));
                }
            }
        }
    }
}
