//! SPIR-V for Vulkan, written word by word.

pub mod grammar;

use crate::ir::*;
use grammar::{
    BuiltIn, Capability, Decoration, ExecutionMode, GlslStd450Op as GLOp, GroupOperation, Op as Code, Scope,
    StorageClass,
};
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

    // The module.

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

    // Types and constants.

    /// The type values of a scalar have; the sign of integers is not one.
    fn held(&self, scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::I8 => Scalar::U8,
            Scalar::I16 => Scalar::U16,
            Scalar::I32 => Scalar::U32,
            Scalar::I64 => Scalar::U64,
            Scalar::F16 if !self.options.float16 => Scalar::F32,
            other => other,
        }
    }

    fn scalar_type(&mut self, scalar: Scalar) -> ID {
        let held = self.held(scalar);
        self.type_id(TypeKey::Scalar(held))
    }

    fn vector_type(&mut self, scalar: Scalar, count: u32) -> ID {
        self.type_id(TypeKey::Vector(scalar, count))
    }

    fn pointer_type(&mut self, class: StorageClass, to: ID) -> ID {
        self.type_id(TypeKey::Pointer(class, to))
    }

    fn type_id(&mut self, key: TypeKey) -> ID {
        if let Some(id) = self.types.get(&key) {
            return *id;
        }
        let (code, operands) = match key {
            TypeKey::Void => (Code::TypeVoid, vec![]),
            TypeKey::Scalar(Scalar::Bool) => (Code::TypeBool, vec![]),
            TypeKey::Scalar(scalar) if scalar.is_float() => {
                match scalar {
                    Scalar::F16 if self.options.float16 => self.capability(Capability::Float16),
                    Scalar::F64 => self.capability(Capability::Float64),
                    _ => {}
                }
                (Code::TypeFloat, vec![scalar.bits()])
            }
            TypeKey::Scalar(scalar) => {
                match scalar.size() {
                    1 => self.capability(Capability::Int8),
                    2 => self.capability(Capability::Int16),
                    8 => self.capability(Capability::Int64),
                    _ => {}
                }
                (Code::TypeInt, vec![scalar.bits(), 0])
            }
            TypeKey::Signed(scalar) => {
                // For the capability.
                self.scalar_type(scalar);
                (Code::TypeInt, vec![scalar.bits(), 1])
            }
            TypeKey::Vector(scalar, count) => (Code::TypeVector, vec![self.type_id(TypeKey::Scalar(scalar)), count]),
            TypeKey::Array(of, length, _) => (Code::TypeArray, vec![of, self.word(length)]),
            TypeKey::RuntimeArray(of) => {
                self.capability(Capability::RuntimeDescriptorArray);
                (Code::TypeRuntimeArray, vec![of])
            }
            TypeKey::Elements(of, _) => (Code::TypeRuntimeArray, vec![of]),
            TypeKey::Struct(of) => (Code::TypeStruct, vec![of]),
            TypeKey::WordPair => {
                let word = self.scalar_type(Scalar::U32);
                (Code::TypeStruct, vec![word, word])
            }
            TypeKey::Pointer(class, to) => (Code::TypePointer, vec![class as u32, to]),
            TypeKey::Image(shape) => {
                let float = self.scalar_type(Scalar::F32);
                let dim = match shape {
                    TextureShape::D2 | TextureShape::D2Array => grammar::Dim::Dim2D,
                    TextureShape::D3 => grammar::Dim::Dim3D,
                    TextureShape::Cube => grammar::Dim::DimCube,
                };
                let unknown = grammar::ImageFormat::Unknown as u32;
                (Code::TypeImage, vec![float, dim as u32, 0, shape.is_array() as u32, 0, 1, unknown])
            }
            TypeKey::StorageImage => {
                self.capability(Capability::StorageImageReadWithoutFormat);
                self.capability(Capability::StorageImageWriteWithoutFormat);
                let float = self.scalar_type(Scalar::F32);
                let unknown = grammar::ImageFormat::Unknown as u32;
                (Code::TypeImage, vec![float, grammar::Dim::Dim2D as u32, 0, 0, 0, 2, unknown])
            }
            TypeKey::SampledImage(shape) => (Code::TypeSampledImage, vec![self.type_id(TypeKey::Image(shape))]),
            TypeKey::Sampler => (Code::TypeSampler, vec![]),
            TypeKey::Matrix(scalar, rows, columns, role) => {
                self.capability(Capability::CooperativeMatrixKHR);
                self.extensions.insert("SPV_KHR_cooperative_matrix");
                let scalar = self.component_type(scalar);
                let operands = [Scope::Subgroup as u32, rows, columns, role].map(|word| self.word(word));
                (Code::TypeCooperativeMatrixKHR, [vec![scalar], operands.to_vec()].concat())
            }
        };
        let id = self.id();
        Self::instruction(&mut self.globals, code, &[vec![id], operands].concat());
        match key {
            TypeKey::Array(_, _, stride) | TypeKey::Elements(_, stride) if stride > 0 => {
                self.decorate(id, Decoration::ArrayStride, &[stride])
            }
            TypeKey::Struct(_) => {
                self.decorate(id, Decoration::Block, &[]);
                self.decorate_member(id, 0, Decoration::Offset, &[0]);
            }
            _ => {}
        }
        self.types.insert(key, id);
        id
    }

    fn word(&mut self, value: u32) -> ID {
        self.constant(Constant::u32(value))
    }

    fn constant(&mut self, constant: Constant) -> ID {
        let held = self.held(constant.scalar);
        let bits = match (constant.scalar, held) {
            (Scalar::F16, Scalar::F32) => half::f16::from_bits(constant.bits as u16).to_f32().to_bits() as u64,
            (_, held) if held.size() == 8 => constant.bits,
            (_, held) => constant.bits & (u64::MAX >> (64 - held.bits())),
        };
        if let Some(id) = self.constants.get(&(held, bits)) {
            return *id;
        }
        let ty = self.scalar_type(held);
        let id = match held {
            Scalar::Bool if bits == 1 => self.global(Code::ConstantTrue, ty, &[]),
            Scalar::Bool => self.global(Code::ConstantFalse, ty, &[]),
            held if held.size() == 8 => self.global(Code::Constant, ty, &[bits as u32, (bits >> 32) as u32]),
            _ => self.global(Code::Constant, ty, &[bits as u32]),
        };
        self.constants.insert((held, bits), id);
        id
    }

    fn integer(&mut self, scalar: Scalar, value: i128) -> ID {
        self.constant(Constant::integer(scalar, value))
    }

    fn float(&mut self, scalar: Scalar, value: f64) -> ID {
        let held = self.held(scalar);
        self.constant(Constant::float(held, value))
    }

    fn value(&self, id: ValueID) -> ID {
        match self.values[id.0 as usize] {
            Some(value) => value,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    // The function.

    /// An input or output of the program.
    fn interface_variable(&mut self, class: StorageClass, ty: ID) -> ID {
        let pointer = self.pointer_type(class, ty);
        let id = self.global(Code::Variable, pointer, &[class as u32]);
        self.interface.push(id);
        id
    }

    /// What the pipeline tells about the invocation, as one word.
    fn builtin_input(&mut self, builtin: BuiltIn, axis: Option<u8>) -> ID {
        if matches!(
            builtin,
            BuiltIn::SubgroupId | BuiltIn::SubgroupSize | BuiltIn::NumSubgroups | BuiltIn::SubgroupLocalInvocationId
        ) {
            self.capability(Capability::GroupNonUniform);
        }
        let word = self.scalar_type(Scalar::U32);
        let ty = if axis.is_some() { self.vector_type(Scalar::U32, 3) } else { word };
        let variable = match self.builtins.get(&(builtin as u32)) {
            Some(id) => *id,
            None => {
                let id = self.interface_variable(StorageClass::Input, ty);
                self.decorate(id, Decoration::BuiltIn, &[builtin as u32]);
                if self.kernel.stage == Stage::Fragment {
                    self.decorate(id, Decoration::Flat, &[]);
                }
                self.builtins.insert(builtin as u32, id);
                id
            }
        };
        let value = self.result(Code::Load, ty, &[variable]);
        match axis {
            Some(axis) => self.result(Code::CompositeExtract, word, &[value, axis as u32]),
            None => value,
        }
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
            self.leave();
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

    /// Whether a shared array of `f32` is declared as `u32`, for atomic
    /// operations the device does not have.
    fn holds_bits(&self, id: SharedID) -> bool {
        self.kernel.shared[id.0 as usize].scalar == Scalar::F32
            && !self.options.shared_float_atomics
            && self.kernel.uses(&|op| {
                let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else { return false };
                matches!(place, MemoryPlace::Shared { id: used, .. } if *used == id)
            })
    }

    /// Matrices ask for Vulkan's own memory model, where memory that others
    /// see has to be marked.
    fn vulkan_memory(&self) -> bool {
        !self.kernel.tiles.is_empty()
    }

    /// How memory that others see is accessed. The alignment is only given for
    /// addresses.
    fn visible(&self, alignment: Option<u32>) -> Vec<u32> {
        let mut access = 0;
        if self.vulkan_memory() {
            access |= grammar::MemoryAccess::NON_PRIVATE_POINTER;
        }
        if alignment.is_some() {
            access |= grammar::MemoryAccess::ALIGNED;
        }
        if access == 0 { Vec::new() } else { std::iter::once(access).chain(alignment).collect() }
    }

    fn null(&mut self, ty: ID) -> ID {
        if let Some(null) = self.nulls.get(&ty) {
            return *null;
        }
        let null = self.global(Code::ConstantNull, ty, &[]);
        self.nulls.insert(ty, null);
        null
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

    fn declare_arguments(&mut self) {
        let size = self.kernel.argument_size;
        let compute = self.kernel.stage == Stage::Compute;
        let direct = compute && size <= self.options.push_constants;
        // Shaders of a pipeline share the push constants: two addresses.
        let words = if direct { size / 4 } else { 4 };
        let word = self.scalar_type(Scalar::U32);
        let array = self.type_id(TypeKey::Array(word, words, 4));
        let block = self.type_id(TypeKey::Struct(array));
        let pointer = self.pointer_type(StorageClass::PushConstant, block);
        let id = self.global(Code::Variable, pointer, &[StorageClass::PushConstant as u32]);
        self.interface.push(id);
        self.arguments = Arguments::Words(id);
        if !direct {
            let offset = if self.kernel.stage == Stage::Fragment { 8 } else { 0 };
            self.arguments = Arguments::Address(self.argument(offset, Scalar::U64));
        }
    }

    /// A scalar of the argument block.
    fn argument(&mut self, offset: u32, scalar: Scalar) -> ID {
        let block = match self.arguments {
            Arguments::Words(block) => block,
            Arguments::Address(address) => {
                let place = if offset == 0 {
                    address
                } else {
                    let (wide, offset) = (self.scalar_type(Scalar::U64), self.integer(Scalar::U64, offset as i128));
                    self.result(Code::IAdd, wide, &[address, offset])
                };
                return self.load_from(place, scalar, scalar.size());
            }
        };
        let word = self.scalar_type(Scalar::U32);
        let pointer = self.pointer_type(StorageClass::PushConstant, word);
        let mut words = [0; 2];
        for (i, out) in words.iter_mut().enumerate().take((scalar.size() == 8) as usize + 1) {
            let (zero, index) = (self.word(0), self.word(offset / 4 + i as u32));
            let place = self.result(Code::AccessChain, pointer, &[block, zero, index]);
            *out = self.result(Code::Load, word, &[place]);
        }
        let ty = self.scalar_type(scalar);
        match scalar.size() {
            8 => {
                let pair = self.vector_type(Scalar::U32, 2);
                let pair = self.result(Code::CompositeConstruct, pair, &words);
                self.result(Code::Bitcast, ty, &[pair])
            }
            4 => self.bitcast(Scalar::U32, scalar, words[0]),
            size => {
                let shift = self.word(offset % 4 * 8);
                let shifted = self.result(Code::ShiftRightLogical, word, &[words[0], shift]);
                if scalar == Scalar::F16 {
                    return self.half_from_word(shifted);
                }
                let small = if size == 1 { Scalar::U8 } else { Scalar::U16 };
                let small = self.scalar_type(small);
                self.result(Code::UConvert, small, &[shifted])
            }
        }
    }

    /// The low 16 bits of a word as a half.
    fn half_from_word(&mut self, word: ID) -> ID {
        let pair = self.vector_type(Scalar::F32, 2);
        let float = self.scalar_type(Scalar::F32);
        let pair = self.library_call(GLOp::UnpackHalf2x16, pair, &[word]);
        let value = self.result(Code::CompositeExtract, float, &[pair, 0]);
        self.convert_float(Scalar::F32, Scalar::F16, value)
    }

    /// The bits of the nearest half in the low 16 of a word.
    fn word_from_half(&mut self, value: ID) -> ID {
        let value = self.convert_float(Scalar::F16, Scalar::F32, value);
        let (pair, zero) = (self.vector_type(Scalar::F32, 2), self.float(Scalar::F32, 0.0));
        let pair = self.result(Code::CompositeConstruct, pair, &[value, zero]);
        let word = self.scalar_type(Scalar::U32);
        self.library_call(GLOp::PackHalf2x16, word, &[pair])
    }

    /// The nearest half of an `f32` that stands for one.
    fn round_half(&mut self, value: ID) -> ID {
        let word = self.word_from_half(value);
        self.half_from_word(word)
    }

    /// Converts between float types as they are held.
    fn convert_float(&mut self, from: Scalar, to: Scalar, value: ID) -> ID {
        if self.held(from) == self.held(to) {
            return value;
        }
        let ty = self.scalar_type(to);
        self.result(Code::FConvert, ty, &[value])
    }

    fn compute_interface(&mut self) {
        let size = self.kernel.workgroup;
        let mut local = size;
        if Self::uses_subgroups(self.kernel) && self.options.maximal_reconvergence {
            self.extensions.insert("SPV_KHR_maximal_reconvergence");
            self.modes.push((ExecutionMode::MaximallyReconvergesKHR, vec![]));
        }
        if Self::has_full_subgroups(self.kernel, self.options.lanes) {
            // Only a flat workgroup is sure to be made of whole subgroups. An
            // invocation finds its position by its subgroup and lane, so that
            // neighbours are in the same subgroup.
            local = [size.iter().product(), 1, 1];
            let subgroup = self.builtin_input(BuiltIn::SubgroupId, None);
            let lanes = self.builtin_input(BuiltIn::SubgroupSize, None);
            let lane = self.builtin_input(BuiltIn::SubgroupLocalInvocationId, None);
            let word = self.scalar_type(Scalar::U32);
            let first = self.result(Code::IMul, word, &[subgroup, lanes]);
            self.local_index = Some(self.result(Code::IAdd, word, &[first, lane]));
        }
        self.modes.push((ExecutionMode::LocalSize, local.to_vec()));
    }

    /// Each varying's variable, type, and location and component. Floats and
    /// the rest have locations of their own.
    fn varying_places(&self) -> Vec<(LocalID, Scalar, [u32; 2])> {
        let varyings = &self.kernel.interface.varyings;
        let floats = varyings.iter().filter(|(_, v)| v.scalar.is_float()).count() as u32;
        let (mut float, mut other) = (0, floats.next_multiple_of(4));
        let places = varyings.iter().map(|(id, varying)| {
            let next = if varying.scalar.is_float() { &mut float } else { &mut other };
            let place = [*next / 4, *next % 4];
            *next += 1;
            (*id, varying.scalar, place)
        });
        places.collect()
    }

    /// What a varying is on its way.
    fn varying_type(scalar: Scalar) -> Scalar {
        if scalar.is_float() { Scalar::F32 } else { Scalar::U32 }
    }

    fn vertex_interface(&mut self) {
        for (local, scalar, [location, component]) in self.varying_places() {
            let ty = self.scalar_type(Self::varying_type(scalar));
            let id = self.interface_variable(StorageClass::Output, ty);
            self.decorate(id, Decoration::Location, &[location]);
            self.decorate(id, Decoration::Component, &[component]);
            self.outputs.push((local, scalar, id));
        }
    }

    fn fragment_interface(&mut self) {
        let kernel = self.kernel;
        self.modes.push((ExecutionMode::OriginUpperLeft, vec![]));
        for (local, scalar, [location, component]) in self.varying_places() {
            let way = Self::varying_type(scalar);
            let ty = self.scalar_type(way);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::Location, &[location]);
            self.decorate(id, Decoration::Component, &[component]);
            if !scalar.is_float() {
                self.decorate(id, Decoration::Flat, &[]);
            }
            let value = self.result(Code::Load, ty, &[id]);
            let value = if scalar.is_float() {
                self.convert_float(way, scalar, value)
            } else {
                self.bitcast(way, scalar, value)
            };
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if let Some(position) = kernel.interface.fragment_position {
            let ty = self.vector_type(Scalar::F32, 4);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::BuiltIn, &[BuiltIn::FragCoord as u32]);
            let value = self.result(Code::Load, ty, &[id]);
            let float = self.scalar_type(Scalar::F32);
            for (component, local) in (0..).zip(position) {
                let value = self.result(Code::CompositeExtract, float, &[value, component]);
                self.act(Code::Store, &[self.locals[local.0 as usize], value]);
            }
        }
        if let Some(local) = kernel.interface.front_facing {
            let ty = self.scalar_type(Scalar::Bool);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::BuiltIn, &[BuiltIn::FrontFacing as u32]);
            let value = self.result(Code::Load, ty, &[id]);
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if kernel.interface.depth.is_some() {
            self.modes.push((ExecutionMode::DepthReplacing, vec![]));
        }
    }

    /// Writes the outputs of a shader and ends the invocation.
    fn leave(&mut self) {
        let float = self.scalar_type(Scalar::F32);
        for (local, scalar, id) in self.outputs.clone() {
            let ty = self.scalar_type(scalar);
            let value = self.result(Code::Load, ty, &[self.locals[local.0 as usize]]);
            let way = Self::varying_type(scalar);
            let value = if scalar.is_float() {
                self.convert_float(scalar, way, value)
            } else {
                self.bitcast(scalar, way, value)
            };
            self.act(Code::Store, &[id, value]);
        }
        let mut vectors: Vec<(u32, [LocalID; 4], Option<u32>)> = Vec::new();
        if let Some(position) = self.kernel.interface.position {
            vectors.push((u32::MAX, position, None));
        }
        for (location, color) in (0..).zip(&self.kernel.interface.colors) {
            vectors.push((location, *color, Some(location)));
        }
        for (key, locals, location) in vectors {
            let ty = self.vector_type(Scalar::F32, 4);
            let id = self.output(key, ty, |this, id| match location {
                Some(location) => this.decorate(id, Decoration::Location, &[location]),
                None => {
                    this.decorate(id, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
                    // Equal positions of two pipelines give equal depths.
                    this.decorate(id, Decoration::Invariant, &[]);
                }
            });
            let parts = locals.map(|local| self.result(Code::Load, float, &[self.locals[local.0 as usize]]));
            let value = self.result(Code::CompositeConstruct, ty, &parts);
            self.act(Code::Store, &[id, value]);
        }
        if let Some(local) = self.kernel.interface.depth {
            let id = self.output(u32::MAX - 1, float, |this, id| {
                this.decorate(id, Decoration::BuiltIn, &[BuiltIn::FragDepth as u32]);
            });
            let value = self.result(Code::Load, float, &[self.locals[local.0 as usize]]);
            self.act(Code::Store, &[id, value]);
        }
        self.act(Code::Return, &[]);
    }

    /// The output variable with a number, which is made at its first use.
    fn output(&mut self, key: u32, ty: ID, decorate: impl FnOnce(&mut Self, ID)) -> ID {
        // Outputs share the map with inputs, whose numbers are smaller.
        let key = key.wrapping_add(1 << 31);
        if let Some(id) = self.builtins.get(&key) {
            return *id;
        }
        let id = self.interface_variable(StorageClass::Output, ty);
        decorate(self, id);
        self.builtins.insert(key, id);
        id
    }

    // Statements.

    fn label(&mut self, id: ID) {
        self.act(Code::Label, &[id]);
    }

    fn jump(&mut self, to: ID) {
        self.act(Code::Branch, &[to]);
    }

    /// Writes a block, and tells whether its end is reached.
    fn block(&mut self, block: &Block) -> bool {
        block.iter().all(|statement| self.statement(statement))
    }

    /// Writes a statement, and tells whether the next one is reached.
    fn statement(&mut self, statement: &Statement) -> bool {
        match statement {
            Statement::Let(id, op) => {
                let value = self.operation(*id, op);
                self.values[id.0 as usize] = Some(value);
            }
            Statement::Texture(ids, op) => self.texture(ids, op),
            Statement::StoreTexture { texture, at, value } => {
                let image = self.storage_image(*texture);
                let [x, y] = at.map(|v| self.value(v));
                let place = self.vector_type(Scalar::U32, 2);
                let place = self.result(Code::CompositeConstruct, place, &[x, y]);
                let texel = self.vector_type(Scalar::F32, 4);
                let texel = self.result(Code::CompositeConstruct, texel, &value.map(|v| self.value(v)));
                self.act(Code::ImageWrite, &[image, place, texel]);
            }
            Statement::Store { address, value } => {
                let scalar = self.kernel.scalar(*value);
                let value = self.value(*value);
                self.guarded(address, None, |this| {
                    let place = this.place(address);
                    this.store_to(place, scalar, address.stride, value);
                    None
                });
            }
            Statement::StoreLocal { id, index, value } => {
                let scalar = self.kernel.scalar(*value);
                let place = self.element(StorageClass::Function, self.locals[id.0 as usize], *index, scalar);
                self.act(Code::Store, &[place, self.value(*value)]);
            }
            Statement::StoreShared { id, index, value } => {
                let (scalar, array) = self.shared[id.0 as usize];
                let place = self.element(StorageClass::Workgroup, array, Some(*index), scalar);
                let value = self.bitcast(self.kernel.scalar(*value), scalar, self.value(*value));
                self.act(Code::Store, &[vec![place, value], self.visible(None)].concat());
            }
            Statement::If { condition, then, otherwise } => {
                let (first, second, merge) = (self.id(), self.id(), self.id());
                let condition = self.value(*condition);
                let second_or_merge = if otherwise.is_empty() { merge } else { second };
                self.act(Code::SelectionMerge, &[merge, 0]);
                self.act(Code::BranchConditional, &[condition, first, second_or_merge]);
                self.label(first);
                let mut reached = self.block(then);
                if reached {
                    self.jump(merge);
                }
                if otherwise.is_empty() {
                    reached = true;
                } else {
                    self.label(second);
                    if self.block(otherwise) {
                        self.jump(merge);
                        reached = true;
                    }
                }
                self.label(merge);
                if !reached {
                    self.act(Code::Unreachable, &[]);
                }
                return reached;
            }
            Statement::For { index, start, end, body } => {
                let scalar = self.kernel.scalar(*index);
                let (ty, bool) = (self.scalar_type(scalar), self.scalar_type(Scalar::Bool));
                let variable = self.variable(ty);
                self.act(Code::Store, &[variable, self.value(*start)]);
                let end = self.value(*end);
                let [head, check, inside, next, exit] = std::array::from_fn(|_| self.id());
                self.jump(head);
                self.label(head);
                self.act(Code::LoopMerge, &[exit, next, 0]);
                self.jump(check);
                self.label(check);
                let i = self.result(Code::Load, ty, &[variable]);
                let less = if scalar.is_signed() { Code::SLessThan } else { Code::ULessThan };
                let more = self.result(less, bool, &[i, end]);
                self.act(Code::BranchConditional, &[more, inside, exit]);
                self.label(inside);
                self.values[index.0 as usize] = Some(i);
                self.loops.push((exit, next));
                if self.block(body) {
                    self.jump(next);
                }
                self.loops.pop();
                self.label(next);
                let one = self.integer(scalar, 1);
                let i = self.result(Code::Load, ty, &[variable]);
                let raised = self.result(Code::IAdd, ty, &[i, one]);
                self.act(Code::Store, &[variable, raised]);
                self.jump(head);
                self.label(exit);
            }
            Statement::While { head, condition, body } => {
                let [start, first, inside, next, exit] = std::array::from_fn(|_| self.id());
                self.jump(start);
                self.label(start);
                self.act(Code::LoopMerge, &[exit, next, 0]);
                self.jump(first);
                self.label(first);
                self.loops.push((exit, next));
                if self.block(head) {
                    self.act(Code::BranchConditional, &[self.value(*condition), inside, exit]);
                    self.label(inside);
                    if self.block(body) {
                        self.jump(next);
                    }
                }
                self.loops.pop();
                self.label(next);
                self.jump(start);
                self.label(exit);
            }
            Statement::Break | Statement::Continue => {
                if let Some((exit, next)) = self.loops.last().copied() {
                    self.jump(if matches!(statement, Statement::Break) { exit } else { next });
                    return false;
                }
            }
            Statement::Return => {
                self.leave();
                return false;
            }
            Statement::Discard => {
                self.capability(Capability::DemoteToHelperInvocation);
                self.before_1_6("SPV_EXT_demote_to_helper_invocation");
                self.act(Code::DemoteToHelperInvocation, &[]);
            }
            Statement::Barrier => {
                use grammar::MemorySemantics as S;
                let mut semantics = S::ACQUIRE_RELEASE | S::UNIFORM_MEMORY | S::WORKGROUP_MEMORY | S::IMAGE_MEMORY;
                if self.vulkan_memory() {
                    semantics |= S::MAKE_AVAILABLE | S::MAKE_VISIBLE;
                }
                let scope = self.word(Scope::Workgroup as u32);
                let semantics = self.word(semantics);
                self.act(Code::ControlBarrier, &[scope, scope, semantics]);
            }
            Statement::TileZero(tile) => {
                let id = self.tiles[tile.0 as usize];
                let tile = self.kernel.tiles[tile.0 as usize];
                let ty = self.tile_type(&tile);
                let zero = self.component_type(tile.scalar());
                let zero = self.null(zero);
                let zero = self.result(Code::CompositeConstruct, ty, &[zero]);
                self.act(Code::Store, &[id, zero]);
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                let id = self.tiles[tile.0 as usize];
                let tile = self.kernel.tiles[tile.0 as usize];
                let (pointer, access) = self.tile_place(place, &tile, *transposed);
                let (ty, layout, stride) = (self.tile_type(&tile), self.layout(*transposed), self.value(*stride));
                let operands = [vec![pointer, layout, stride], access].concat();
                let value = self.result(Code::CooperativeMatrixLoadKHR, ty, &operands);
                self.act(Code::Store, &[id, value]);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                let id = self.tiles[tile.0 as usize];
                let tile = self.kernel.tiles[tile.0 as usize];
                let (pointer, access) = self.tile_place(place, &tile, *transposed);
                let ty = self.tile_type(&tile);
                let value = self.result(Code::Load, ty, &[id]);
                let (layout, stride) = (self.layout(*transposed), self.value(*stride));
                let operands = [vec![pointer, value, layout, stride], access].concat();
                self.act(Code::CooperativeMatrixStoreKHR, &operands);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let kinds = [a, b, accumulator, accumulator].map(|tile| self.kernel.tiles[tile.0 as usize].scalar());
                let [c, a, b] = [accumulator, a, b].map(|tile| {
                    let ty = self.tile_type(&self.kernel.tiles[tile.0 as usize]);
                    self.result(Code::Load, ty, &[self.tiles[tile.0 as usize]])
                });
                let ty = self.tile_type(&self.kernel.tiles[accumulator.0 as usize]);
                let mut operands = vec![a, b, c];
                // Which of the three and the result have a sign.
                let signs = (0..).zip(kinds).filter(|(_, kind)| kind.is_signed() && kind.is_integer());
                let signs = signs.fold(0u32, |signs, (bit, _)| signs | 1 << bit);
                if signs != 0 {
                    operands.push(signs);
                }
                let sum = self.result(Code::CooperativeMatrixMulAddKHR, ty, &operands);
                self.act(Code::Store, &[self.tiles[accumulator.0 as usize], sum]);
            }
        }
        true
    }

    fn layout(&mut self, transposed: bool) -> ID {
        use grammar::CooperativeMatrixLayout as Layout;
        self.word(if transposed { Layout::ColumnMajorKHR } else { Layout::RowMajorKHR } as u32)
    }

    /// The type of a matrix's elements, whose sign is part of it.
    fn component_type(&mut self, scalar: Scalar) -> ID {
        if scalar.is_integer() && scalar.is_signed() {
            self.type_id(TypeKey::Signed(scalar))
        } else {
            self.scalar_type(scalar)
        }
    }

    fn tile_type(&mut self, tile: &Tile) -> ID {
        let role = match tile.role {
            TileUse::A => grammar::CooperativeMatrixUse::MatrixAKHR,
            TileUse::B => grammar::CooperativeMatrixUse::MatrixBKHR,
            TileUse::Accumulator => grammar::CooperativeMatrixUse::MatrixAccumulatorKHR,
        };
        self.type_id(TypeKey::Matrix(tile.scalar(), tile.rows(), tile.columns(), role as u32))
    }

    fn tile_place(&mut self, place: &MemoryPlace, tile: &Tile, transposed: bool) -> (ID, Vec<u32>) {
        let scalar = tile.scalar();
        match place {
            MemoryPlace::Buffer(address) => {
                // Matrices are loaded from arrays.
                let class = StorageClass::PhysicalStorageBuffer;
                let ty = self.scalar_type(scalar);
                let elements = self.type_id(TypeKey::Elements(ty, scalar.size()));
                let block = self.type_id(TypeKey::Struct(elements));
                let (block, element) = (self.pointer_type(class, block), self.pointer_type(class, ty));
                let place = self.place(address);
                self.storage_access(scalar);
                let block = self.result(Code::ConvertUToPtr, block, &[place]);
                let first = self.word(0);
                let pointer = self.result(Code::AccessChain, element, &[block, first, first]);
                // As much as Vulkan asks for: a row (or column), or 16 bytes.
                let line = if transposed { tile.rows() } else { tile.columns() };
                let alignment = (line * scalar.size()).min(Self::TILE_ALIGNMENT);
                (pointer, self.visible(Some(alignment)))
            }
            MemoryPlace::Shared { id, index } => {
                let (_, array) = self.shared[id.0 as usize];
                (self.element(StorageClass::Workgroup, array, Some(*index), scalar), self.visible(None))
            }
        }
    }

    // Memory.

    /// The address of an element.
    fn place(&mut self, address: &Address) -> ID {
        self.place_of(address, self.value(address.index))
    }

    /// The address of the element `index` in place of the address's own.
    fn place_of(&mut self, address: &Address, index: ID) -> ID {
        let wide = self.scalar_type(Scalar::U64);
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => match self.parameters[index as usize] {
                Some(root) => root,
                None => unreachable!("the parameter is a buffer"),
            },
        };
        let mut index = self.result(Code::UConvert, wide, &[index]);
        if let Some(base) = address.base {
            index = self.result(Code::IAdd, wide, &[self.value(base), index]);
        }
        let stride = self.integer(Scalar::U64, address.stride as i128);
        let bytes = self.result(Code::IMul, wide, &[index, stride]);
        let mut place = self.result(Code::IAdd, wide, &[root, bytes]);
        if address.offset > 0 {
            let offset = self.integer(Scalar::U64, address.offset as i128);
            place = self.result(Code::IAdd, wide, &[place, offset]);
        }
        place
    }

    fn storage_access(&mut self, scalar: Scalar) {
        match scalar.size() {
            1 => self.capability(Capability::StorageBuffer8BitAccess),
            2 => self.capability(Capability::StorageBuffer16BitAccess),
            _ => {}
        }
    }

    /// The type an element is in memory, whose halves are kept as bits if
    /// kernels cannot compute with them.
    fn stored(&self, scalar: Scalar) -> Scalar {
        match (scalar, self.held(scalar)) {
            (Scalar::F16, Scalar::F32) => Scalar::U16,
            (_, held) => held,
        }
    }

    fn alignment(scalar: Scalar, stride: u32) -> u32 {
        if stride.is_multiple_of(scalar.size()) { scalar.size() } else { 1 }
    }

    fn buffer_pointer(&mut self, place: ID, scalar: Scalar) -> ID {
        self.storage_access(scalar);
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(StorageClass::PhysicalStorageBuffer, ty);
        self.result(Code::ConvertUToPtr, pointer, &[place])
    }

    fn load_from(&mut self, place: ID, scalar: Scalar, stride: u32) -> ID {
        let stored = self.stored(scalar);
        let pointer = self.buffer_pointer(place, stored);
        let ty = self.scalar_type(stored);
        let access = self.visible(Some(Self::alignment(stored, stride)));
        let value = self.result(Code::Load, ty, &[vec![pointer], access].concat());
        if scalar == Scalar::F16 && stored == Scalar::U16 {
            let word = self.scalar_type(Scalar::U32);
            let word = self.result(Code::UConvert, word, &[value]);
            return self.half_from_word(word);
        }
        value
    }

    fn store_to(&mut self, place: ID, scalar: Scalar, stride: u32, mut value: ID) {
        let stored = self.stored(scalar);
        if scalar == Scalar::F16 && stored == Scalar::U16 {
            let (word, short) = (self.word_from_half(value), self.scalar_type(Scalar::U16));
            value = self.result(Code::UConvert, short, &[word]);
        }
        let pointer = self.buffer_pointer(place, stored);
        let access = self.visible(Some(Self::alignment(stored, stride)));
        self.act(Code::Store, &[vec![pointer, value], access].concat());
    }

    /// Does something with an element if it is inside. The result is zero if
    /// it is not.
    fn guarded(&mut self, address: &Address, scalar: Option<Scalar>, f: impl FnOnce(&mut Self) -> Option<ID>) -> ID {
        let Some(bound) = address.bound else { return f(self).unwrap_or(0) };
        let bool = self.scalar_type(Scalar::Bool);
        let operands = [self.value(address.index), self.value(bound)];
        let inside = self.result(Code::ULessThan, bool, &operands);
        let result = scalar.map(|scalar| {
            let ty = self.scalar_type(scalar);
            let (variable, zero) = (self.variable(ty), self.null(ty));
            self.act(Code::Store, &[variable, zero]);
            (ty, variable)
        });
        let (then, merge) = (self.id(), self.id());
        self.act(Code::SelectionMerge, &[merge, 0]);
        self.act(Code::BranchConditional, &[inside, then, merge]);
        self.label(then);
        let value = f(self);
        if let (Some((_, variable)), Some(value)) = (result, value) {
            self.act(Code::Store, &[variable, value]);
        }
        self.jump(merge);
        self.label(merge);
        match result {
            Some((ty, variable)) => self.result(Code::Load, ty, &[variable]),
            None => 0,
        }
    }

    /// A pointer to a variable or to an element of an array.
    fn element(&mut self, class: StorageClass, variable: ID, index: Option<ValueID>, scalar: Scalar) -> ID {
        let Some(index) = index else { return variable };
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(class, ty);
        self.result(Code::AccessChain, pointer, &[variable, self.value(index)])
    }

    fn atomic(&mut self, op: &Op, id: ValueID) -> ID {
        let scalar = self.kernel.scalar(id);
        let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else {
            unreachable!("only atomic operations come here")
        };
        if scalar.size() == 8 {
            self.capability(Capability::Int64Atomics);
        }
        if self.vulkan_memory() {
            self.capability(Capability::VulkanMemoryModelDeviceScope);
        }
        match place {
            MemoryPlace::Buffer(address) => self.guarded(address, Some(scalar), |this| {
                let place = this.place(address);
                // Only additions need to know that the bits are a float.
                let adds = matches!(op, Op::Atomic { op: AtomicOp::Add, .. });
                let seen = if scalar == Scalar::F32 && !adds { Scalar::U32 } else { scalar };
                let pointer = this.buffer_pointer(place, seen);
                Some(this.atomic_at(op, pointer, scalar, seen))
            }),
            MemoryPlace::Shared { id, index } => {
                let (of, array) = self.shared[id.0 as usize];
                let pointer = self.element(StorageClass::Workgroup, array, Some(*index), of);
                self.atomic_at(op, pointer, scalar, of)
            }
        }
    }

    /// `seen` is the type behind the pointer.
    fn atomic_at(&mut self, op: &Op, pointer: ID, scalar: Scalar, seen: Scalar) -> ID {
        let ty = self.scalar_type(seen);
        let (scope, relaxed) = (self.word(Scope::Device as u32), self.word(0));
        let place = [pointer, scope, relaxed];
        let result = match op {
            Op::CompareExchange { expected, value, .. } => {
                let (expected, value) = (self.value(*expected), self.value(*value));
                let expected = self.bitcast(scalar, seen, expected);
                let value = self.bitcast(scalar, seen, value);
                let operands = [pointer, scope, relaxed, relaxed, value, expected];
                self.result(Code::AtomicCompareExchange, ty, &operands)
            }
            Op::Atomic { op, value, .. } => {
                let value = self.value(*value);
                let value = self.bitcast(scalar, seen, value);
                let signed = scalar.is_signed();
                let code = match op {
                    AtomicOp::Load => {
                        let result = self.result(Code::AtomicLoad, ty, &place);
                        return self.bitcast(seen, scalar, result);
                    }
                    AtomicOp::Store => {
                        self.act(Code::AtomicStore, &[pointer, scope, relaxed, value]);
                        return self.bitcast(seen, scalar, value);
                    }
                    AtomicOp::Add if scalar == Scalar::F32 => {
                        self.capability(Capability::AtomicFloat32AddEXT);
                        self.extensions.insert("SPV_EXT_shader_atomic_float_add");
                        Code::AtomicFAddEXT
                    }
                    AtomicOp::Add => Code::AtomicIAdd,
                    AtomicOp::Sub => Code::AtomicISub,
                    AtomicOp::Min if signed => Code::AtomicSMin,
                    AtomicOp::Min => Code::AtomicUMin,
                    AtomicOp::Max if signed => Code::AtomicSMax,
                    AtomicOp::Max => Code::AtomicUMax,
                    AtomicOp::And => Code::AtomicAnd,
                    AtomicOp::Or => Code::AtomicOr,
                    AtomicOp::Xor => Code::AtomicXor,
                    AtomicOp::Exchange => Code::AtomicExchange,
                };
                self.result(code, ty, &[pointer, scope, relaxed, value])
            }
            _ => unreachable!("only atomic operations come here"),
        };
        self.bitcast(seen, scalar, result)
    }

    // Operations.

    fn operation(&mut self, id: ValueID, op: &Op) -> ID {
        let scalar = self.kernel.scalar(id);
        let ty = self.scalar_type(scalar);
        match op {
            Op::Constant(constant) => self.constant(*constant),
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::AddressOf(index) => match self.parameters[*index as usize] {
                Some(root) => root,
                None => unreachable!("the parameter is a buffer"),
            },
            Op::Unary(op, a) => {
                let a = self.value(*a);
                self.unary(scalar, *op, a)
            }
            Op::Binary(op, a, b) => {
                let (a, b) = (self.value(*a), self.value(*b));
                self.binary(scalar, *op, a, b)
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let (a, b) = (self.value(*a), self.value(*b));
                self.compare(of, *op, a, b)
            }
            Op::Select(c, a, b) => {
                let operands = [self.value(*c), self.value(*a), self.value(*b)];
                self.result(Code::Select, ty, &operands)
            }
            Op::Fma(a, b, c) => {
                let operands = [self.value(*a), self.value(*b), self.value(*c)];
                let own = match self.held(scalar) {
                    Scalar::F16 => self.options.fma[0],
                    Scalar::F64 => self.options.fma[2],
                    _ => self.options.fma[1],
                };
                if own {
                    self.capability(Capability::FMAKHR);
                    self.extensions.insert("SPV_KHR_fma");
                    self.result(Code::FmaKHR, ty, &operands)
                } else {
                    self.library_call(GLOp::Fma, ty, &operands)
                }
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.value(*a);
                self.cast(from, scalar, a)
            }
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.value(*a);
                self.bitcast(from, scalar, a)
            }
            Op::Dot4 { signed, a, b } if !self.options.dot_products => {
                let code = if *signed { Code::BitFieldSExtract } else { Code::BitFieldUExtract };
                let (a, b, size) = (self.value(*a), self.value(*b), self.word(8));
                let mut sum = self.word(0);
                for start in [0, 8, 16, 24] {
                    let start = self.word(start);
                    let [a, b] = [a, b].map(|bytes| self.result(code, ty, &[bytes, start, size]));
                    let product = self.result(Code::IMul, ty, &[a, b]);
                    sum = self.result(Code::IAdd, ty, &[sum, product]);
                }
                sum
            }
            Op::Dot4 { signed, a, b } => {
                self.before_1_6("SPV_KHR_integer_dot_product");
                self.capability(Capability::DotProduct);
                self.capability(Capability::DotProductInput4x8BitPacked);
                let code = if *signed { Code::SDot } else { Code::UDot };
                let format = grammar::PackedVectorFormat::PackedVectorFormat4x8Bit as u32;
                let operands = [self.value(*a), self.value(*b), format];
                self.result(code, ty, &operands)
            }
            Op::Load(address) => match address.bound {
                None => {
                    let place = self.place(address);
                    self.load_from(place, scalar, address.stride)
                }
                Some(bound) => {
                    // Without a branch, so that loads need not wait for each
                    // other: outside, element 0 is read and not used.
                    let (bool, word) = (self.scalar_type(Scalar::Bool), self.scalar_type(Scalar::U32));
                    let (index, bound, zero) = (self.value(address.index), self.value(bound), self.word(0));
                    let inside = self.result(Code::ULessThan, bool, &[index, bound]);
                    let index = self.result(Code::Select, word, &[inside, index, zero]);
                    let place = self.place_of(address, index);
                    let value = self.load_from(place, scalar, address.stride);
                    let zero = self.null(ty);
                    self.result(Code::Select, ty, &[inside, value, zero])
                }
            },
            Op::LoadLocal { id, index } => {
                let place = self.element(StorageClass::Function, self.locals[id.0 as usize], *index, scalar);
                self.result(Code::Load, ty, &[place])
            }
            Op::LoadShared { id, index } => {
                let (held, array) = self.shared[id.0 as usize];
                let place = self.element(StorageClass::Workgroup, array, Some(*index), held);
                let ty = self.scalar_type(held);
                let value = self.result(Code::Load, ty, &[vec![place], self.visible(None)].concat());
                self.bitcast(held, scalar, value)
            }
            Op::Subgroup(op, a) => {
                self.capability(Capability::GroupNonUniformArithmetic);
                let (float, signed) = (scalar.is_float(), scalar.is_signed());
                let code = match op {
                    SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd if float => {
                        Code::GroupNonUniformFAdd
                    }
                    SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => Code::GroupNonUniformIAdd,
                    SubgroupOp::Mul if float => Code::GroupNonUniformFMul,
                    SubgroupOp::Mul => Code::GroupNonUniformIMul,
                    SubgroupOp::Min if float => Code::GroupNonUniformFMin,
                    SubgroupOp::Min if signed => Code::GroupNonUniformSMin,
                    SubgroupOp::Min => Code::GroupNonUniformUMin,
                    SubgroupOp::Max if float => Code::GroupNonUniformFMax,
                    SubgroupOp::Max if signed => Code::GroupNonUniformSMax,
                    SubgroupOp::Max => Code::GroupNonUniformUMax,
                    SubgroupOp::And => Code::GroupNonUniformBitwiseAnd,
                    SubgroupOp::Or => Code::GroupNonUniformBitwiseOr,
                    SubgroupOp::Xor => Code::GroupNonUniformBitwiseXor,
                };
                let operation = match op {
                    SubgroupOp::ExclusiveAdd => GroupOperation::ExclusiveScan,
                    SubgroupOp::InclusiveAdd => GroupOperation::InclusiveScan,
                    _ => GroupOperation::Reduce,
                };
                let operands = [self.word(Scope::Subgroup as u32), operation as u32, self.value(*a)];
                self.result(code, ty, &operands)
            }
            Op::Shuffle(a, lane) => {
                self.capability(Capability::GroupNonUniformShuffle);
                let operands = [self.word(Scope::Subgroup as u32), self.value(*a), self.value(*lane)];
                self.result(Code::GroupNonUniformShuffle, ty, &operands)
            }
            Op::Any(a) | Op::All(a) => {
                self.capability(Capability::GroupNonUniformVote);
                let code = if matches!(op, Op::Any(_)) { Code::GroupNonUniformAny } else { Code::GroupNonUniformAll };
                let operands = [self.word(Scope::Subgroup as u32), self.value(*a)];
                self.result(code, ty, &operands)
            }
            Op::Atomic { .. } | Op::CompareExchange { .. } => self.atomic(op, id),
        }
    }

    fn builtin(&mut self, builtin: Builtin) -> ID {
        let word = self.scalar_type(Scalar::U32);
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::LocalID(axis) => match self.local_index {
                None => self.builtin_input(BuiltIn::LocalInvocationId, Some(axis)),
                Some(index) => {
                    let below = self.word(size[..axis as usize].iter().product());
                    let width = self.word(size[axis as usize]);
                    let index = self.result(Code::UDiv, word, &[index, below]);
                    self.result(Code::UMod, word, &[index, width])
                }
            },
            Builtin::GroupID(axis) => self.builtin_input(BuiltIn::WorkgroupId, Some(axis)),
            Builtin::GroupCount(axis) => self.builtin_input(BuiltIn::NumWorkgroups, Some(axis)),
            Builtin::Lane => self.builtin_input(BuiltIn::SubgroupLocalInvocationId, None),
            Builtin::SubgroupSize => self.builtin_input(BuiltIn::SubgroupSize, None),
            Builtin::SubgroupID => self.builtin_input(BuiltIn::SubgroupId, None),
            Builtin::SubgroupCount => self.builtin_input(BuiltIn::NumSubgroups, None),
            Builtin::VertexIndex => self.builtin_input(BuiltIn::VertexIndex, None),
            Builtin::InstanceIndex => self.builtin_input(BuiltIn::InstanceIndex, None),
        }
    }

    fn unary(&mut self, scalar: Scalar, op: UnaryOp, a: ID) -> ID {
        let ty = self.scalar_type(scalar);
        let word = self.scalar_type(Scalar::U32);
        match op {
            UnaryOp::Neg if scalar.is_float() => self.result(Code::FNegate, ty, &[a]),
            UnaryOp::Neg => self.result(Code::SNegate, ty, &[a]),
            UnaryOp::Not if scalar == Scalar::Bool => self.result(Code::LogicalNot, ty, &[a]),
            UnaryOp::Not => self.result(Code::Not, ty, &[a]),
            UnaryOp::Abs if scalar.is_float() => self.library_call(GLOp::FAbs, ty, &[a]),
            UnaryOp::Abs if scalar.is_signed() => {
                let (bool, zero) = (self.scalar_type(Scalar::Bool), self.integer(scalar, 0));
                let below = self.result(Code::SLessThan, bool, &[a, zero]);
                let negative = self.result(Code::SNegate, ty, &[a]);
                self.result(Code::Select, ty, &[below, negative, a])
            }
            UnaryOp::Abs => a,
            UnaryOp::Floor => self.library_call(GLOp::Floor, ty, &[a]),
            UnaryOp::Ceil => self.library_call(GLOp::Ceil, ty, &[a]),
            UnaryOp::Round => self.library_call(GLOp::RoundEven, ty, &[a]),
            UnaryOp::Trunc => self.library_call(GLOp::Trunc, ty, &[a]),
            UnaryOp::Sqrt => self.library_call(GLOp::Sqrt, ty, &[a]),
            UnaryOp::Rsqrt => self.library_call(GLOp::InverseSqrt, ty, &[a]),
            UnaryOp::CountOnes => self.result(Code::BitCount, word, &[a]),
            UnaryOp::ReverseBits => self.result(Code::BitReverse, word, &[a]),
            UnaryOp::LeadingZeros => {
                // Minus one for zero, which makes 32.
                let highest = self.library_call(GLOp::FindUMsb, word, &[a]);
                let last = self.word(31);
                self.result(Code::ISub, word, &[last, highest])
            }
            UnaryOp::TrailingZeros => {
                let lowest = self.library_call(GLOp::FindILsb, word, &[a]);
                // Minus one for zero, which is more than any position.
                let width = self.word(32);
                self.library_call(GLOp::UMin, word, &[lowest, width])
            }
            UnaryOp::DerivativeX => self.derivative(Code::DPdx, scalar, a),
            UnaryOp::DerivativeY => self.derivative(Code::DPdy, scalar, a),
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Ln
            | UnaryOp::Log2
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh => unreachable!("this target uses Mibri's own functions"),
        }
    }

    /// Vulkan derives `f32` only.
    fn derivative(&mut self, code: Code, scalar: Scalar, a: ID) -> ID {
        let ty = self.scalar_type(Scalar::F32);
        let a = self.convert_float(scalar, Scalar::F32, a);
        let result = self.result(code, ty, &[a]);
        self.convert_float(Scalar::F32, scalar, result)
    }

    fn binary(&mut self, scalar: Scalar, op: BinaryOp, a: ID, b: ID) -> ID {
        let ty = self.scalar_type(scalar);
        let (float, signed, bool) = (scalar.is_float(), scalar.is_signed(), scalar == Scalar::Bool);
        let code = match op {
            BinaryOp::Add if float => Code::FAdd,
            BinaryOp::Sub if float => Code::FSub,
            BinaryOp::Mul if float => Code::FMul,
            BinaryOp::Div if float => Code::FDiv,
            BinaryOp::Add => Code::IAdd,
            BinaryOp::Sub => Code::ISub,
            BinaryOp::Mul => Code::IMul,
            BinaryOp::Div if signed => Code::SDiv,
            BinaryOp::Div => Code::UDiv,
            BinaryOp::Rem if signed => {
                // The remainder of negative numbers is undefined in Vulkan.
                let quotient = self.result(Code::SDiv, ty, &[a, b]);
                let product = self.result(Code::IMul, ty, &[quotient, b]);
                return self.result(Code::ISub, ty, &[a, product]);
            }
            BinaryOp::Rem => Code::UMod,
            BinaryOp::Min if float => return self.library_call(GLOp::NMin, ty, &[a, b]),
            BinaryOp::Max if float => return self.library_call(GLOp::NMax, ty, &[a, b]),
            BinaryOp::Min | BinaryOp::Max => {
                let order = if op == BinaryOp::Min { CompareOp::Lt } else { CompareOp::Gt };
                let first = self.compare(scalar, order, a, b);
                return self.result(Code::Select, ty, &[first, a, b]);
            }
            BinaryOp::And if bool => Code::LogicalAnd,
            BinaryOp::Or if bool => Code::LogicalOr,
            BinaryOp::Xor if bool => Code::LogicalNotEqual,
            BinaryOp::And => Code::BitwiseAnd,
            BinaryOp::Or => Code::BitwiseOr,
            BinaryOp::Xor => Code::BitwiseXor,
            BinaryOp::Shl => Code::ShiftLeftLogical,
            BinaryOp::Shr if signed => Code::ShiftRightArithmetic,
            BinaryOp::Shr => Code::ShiftRightLogical,
            BinaryOp::MulHigh => {
                let pair = self.type_id(TypeKey::WordPair);
                let code = if signed { Code::SMulExtended } else { Code::UMulExtended };
                let product = self.result(code, pair, &[a, b]);
                return self.result(Code::CompositeExtract, ty, &[product, 1]);
            }
            BinaryOp::Pow | BinaryOp::Atan2 => unreachable!("this target uses Mibri's own functions"),
        };
        let result = self.result(code, ty, &[a, b]);
        if float {
            // Kernels say themselves what may be contracted.
            self.decorate(result, Decoration::NoContraction, &[]);
        }
        result
    }

    fn compare(&mut self, of: Scalar, op: CompareOp, a: ID, b: ID) -> ID {
        let code = match (op, of.is_float(), of.is_signed()) {
            (CompareOp::Eq, true, _) => Code::FOrdEqual,
            (CompareOp::Ne, true, _) => Code::FUnordNotEqual,
            (CompareOp::Lt, true, _) => Code::FOrdLessThan,
            (CompareOp::Le, true, _) => Code::FOrdLessThanEqual,
            (CompareOp::Gt, true, _) => Code::FOrdGreaterThan,
            (CompareOp::Ge, true, _) => Code::FOrdGreaterThanEqual,
            (CompareOp::Eq, ..) if of == Scalar::Bool => Code::LogicalEqual,
            (CompareOp::Ne, ..) if of == Scalar::Bool => Code::LogicalNotEqual,
            (CompareOp::Eq, ..) => Code::IEqual,
            (CompareOp::Ne, ..) => Code::INotEqual,
            (CompareOp::Lt, _, true) => Code::SLessThan,
            (CompareOp::Le, _, true) => Code::SLessThanEqual,
            (CompareOp::Gt, _, true) => Code::SGreaterThan,
            (CompareOp::Ge, _, true) => Code::SGreaterThanEqual,
            (CompareOp::Lt, ..) => Code::ULessThan,
            (CompareOp::Le, ..) => Code::ULessThanEqual,
            (CompareOp::Gt, ..) => Code::UGreaterThan,
            (CompareOp::Ge, ..) => Code::UGreaterThanEqual,
        };
        let bool = self.scalar_type(Scalar::Bool);
        self.result(code, bool, &[a, b])
    }

    fn cast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let ty = self.scalar_type(to);
        if from == Scalar::Bool {
            let (one, zero) = if to.is_float() {
                (self.float(to, 1.0), self.float(to, 0.0))
            } else {
                (self.integer(to, 1), self.integer(to, 0))
            };
            return self.result(Code::Select, ty, &[a, one, zero]);
        }
        if self.held(Scalar::F16) == Scalar::F32 {
            // Halves have more digits here until they are converted.
            if from == Scalar::F16 {
                let single = self.round_half(a);
                return if to == Scalar::F32 { single } else { self.cast(Scalar::F32, to, single) };
            }
            if to == Scalar::F16 {
                let single = if from == Scalar::F32 { a } else { self.cast(from, Scalar::F32, a) };
                return self.round_half(single);
            }
        }
        match (from.is_float(), to.is_float()) {
            (true, true) => self.convert_float(from, to, a),
            (false, true) if from.is_signed() => self.result(Code::ConvertSToF, ty, &[a]),
            (false, true) => self.result(Code::ConvertUToF, ty, &[a]),
            (true, false) if from == Scalar::F16 => {
                let single = self.convert_float(from, Scalar::F32, a);
                self.cast(Scalar::F32, to, single)
            }
            (true, false) => self.saturate(from, to, a),
            (false, false) if from.size() == to.size() => a,
            (false, false) if from.is_signed() => self.result(Code::SConvert, ty, &[a]),
            (false, false) => self.result(Code::UConvert, ty, &[a]),
        }
    }

    /// Converts as Rust's `as`: beyond the limits it gives the limit, for NaN
    /// zero. The conversion itself is undefined there.
    fn saturate(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (ty, float) = (self.scalar_type(to), self.scalar_type(from));
        let (low, high) = if to.is_signed() {
            (-(1i128 << (to.bits() - 1)), (1i128 << (to.bits() - 1)) - 1)
        } else {
            (0, (1i128 << to.bits()) - 1)
        };
        // The first float beyond the limit, and the last one before.
        let beyond = (high + 1) as f64;
        let digits = if from == Scalar::F64 { 53 } else { 24 };
        let last = if to.bits() > digits { beyond - beyond / 2f64.powi(digits as i32) } else { high as f64 };
        let (least, last) = (self.float(from, low as f64), self.float(from, last));
        let bounded = self.library_call(GLOp::NMax, float, &[a, least]);
        let bounded = self.library_call(GLOp::NMin, float, &[bounded, last]);
        let code = if to.is_signed() { Code::ConvertFToS } else { Code::ConvertFToU };
        let number = self.result(code, ty, &[bounded]);
        let (beyond, highest) = (self.float(from, beyond), self.integer(to, high));
        let too_large = self.compare(from, CompareOp::Ge, a, beyond);
        let number = self.result(Code::Select, ty, &[too_large, highest, number]);
        let (is_nan, zero) = (self.compare(from, CompareOp::Ne, a, a), self.integer(to, 0));
        self.result(Code::Select, ty, &[is_nan, zero, number])
    }

    fn bitcast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (held_from, held_to) = (self.held(from), self.held(to));
        if held_from == held_to {
            return a;
        }
        let ty = self.scalar_type(to);
        if from == Scalar::F16 && held_from == Scalar::F32 {
            let word = self.word_from_half(a);
            return self.result(Code::UConvert, ty, &[word]);
        }
        if to == Scalar::F16 && held_to == Scalar::F32 {
            let word = self.scalar_type(Scalar::U32);
            let word = self.result(Code::UConvert, word, &[a]);
            return self.half_from_word(word);
        }
        self.result(Code::Bitcast, ty, &[a])
    }

    // Textures.

    /// Loads something from an array of descriptors.
    fn descriptor(&mut self, key: TypeKey, binding: u32, index: ID) -> ID {
        let ty = self.type_id(key);
        let variable = match self.images.get(&key) {
            Some(id) => *id,
            None => {
                let class = StorageClass::UniformConstant;
                let array = self.type_id(TypeKey::RuntimeArray(ty));
                let id = self.interface_variable(class, array);
                self.decorate(id, Decoration::DescriptorSet, &[0]);
                self.decorate(id, Decoration::Binding, &[binding]);
                if key == TypeKey::StorageImage && self.kernel.stage != Stage::Compute {
                    self.decorate(id, Decoration::NonWritable, &[]);
                }
                self.images.insert(key, id);
                id
            }
        };
        self.capability(Capability::ShaderNonUniform);
        self.capability(match key {
            TypeKey::StorageImage => Capability::StorageImageArrayNonUniformIndexing,
            _ => Capability::SampledImageArrayNonUniformIndexing,
        });
        let pointer = self.pointer_type(StorageClass::UniformConstant, ty);
        let place = self.result(Code::AccessChain, pointer, &[variable, index]);
        let object = self.result(Code::Load, ty, &[place]);
        for id in [index, place, object] {
            self.decorate(id, Decoration::NonUniform, &[]);
        }
        object
    }

    /// One of the two indices in a handle: the first for sampling, the second
    /// for loading texels, which sees the faces of a cube as layers.
    fn index_of(&mut self, handle: ValueID, second: bool) -> ID {
        let (word, wide) = (self.scalar_type(Scalar::U32), self.scalar_type(Scalar::U64));
        let mut handle = self.value(handle);
        if second {
            let shift = self.word(32);
            handle = self.result(Code::ShiftRightLogical, wide, &[handle, shift]);
        }
        self.result(Code::UConvert, word, &[handle])
    }

    fn storage_image(&mut self, texture: ValueID) -> ID {
        let index = self.index_of(texture, false);
        self.descriptor(TypeKey::StorageImage, Self::STORAGE, index)
    }

    fn texture(&mut self, ids: &[ValueID; 4], op: &TextureOp) {
        let texel = self.vector_type(Scalar::F32, 4);
        let word = self.scalar_type(Scalar::U32);
        let lod = grammar::ImageOperands::LOD;
        let result = match op {
            TextureOp::Sample { texture, sampler, shape, at, layer, level } => {
                let index = self.index_of(*texture, false);
                let image = self.descriptor(TypeKey::Image(*shape), Self::TEXTURES, index);
                let index = self.index_of(*sampler, false);
                let sampler = self.descriptor(TypeKey::Sampler, Self::SAMPLERS, index);
                let combined = self.type_id(TypeKey::SampledImage(*shape));
                let combined = self.result(Code::SampledImage, combined, &[image, sampler]);
                self.decorate(combined, Decoration::NonUniform, &[]);
                let mut place: Vec<ID> = at[..shape.coordinates()].iter().map(|v| self.value(*v)).collect();
                if shape.is_array() {
                    let float = self.scalar_type(Scalar::F32);
                    let layer = self.value(*layer);
                    place.push(self.result(Code::ConvertUToF, float, &[layer]));
                }
                let ty = self.vector_type(Scalar::F32, place.len() as u32);
                let place = self.result(Code::CompositeConstruct, ty, &place);
                match level {
                    LevelOfDetail::Automatic => self.result(Code::ImageSampleImplicitLod, texel, &[combined, place]),
                    LevelOfDetail::Level(level) => {
                        let operands = [combined, place, lod, self.value(*level)];
                        self.result(Code::ImageSampleExplicitLod, texel, &operands)
                    }
                }
            }
            TextureOp::Load { texture, shape, at, level } => {
                let seen = if *shape == TextureShape::Cube { TextureShape::D2Array } else { *shape };
                let index = self.index_of(*texture, true);
                let image = self.descriptor(TypeKey::Image(seen), Self::TEXTURES, index);
                let count = if seen == TextureShape::D2 { 2 } else { 3 };
                let place: Vec<ID> = at[..count].iter().map(|v| self.value(*v)).collect();
                let ty = self.vector_type(Scalar::U32, count as u32);
                let place = self.result(Code::CompositeConstruct, ty, &place);
                let operands = [image, place, lod, self.value(*level)];
                self.result(Code::ImageFetch, texel, &operands)
            }
            TextureOp::Size { texture, shape } => {
                self.capability(Capability::ImageQuery);
                let index = self.index_of(*texture, false);
                let image = self.descriptor(TypeKey::Image(*shape), Self::TEXTURES, index);
                let count = if matches!(shape, TextureShape::D2 | TextureShape::Cube) { 2 } else { 3 };
                let (ty, zero) = (self.vector_type(Scalar::U32, count), self.word(0));
                let size = self.result(Code::ImageQuerySizeLod, ty, &[image, zero]);
                let mut parts: Vec<ID> =
                    (0..count).map(|i| self.result(Code::CompositeExtract, word, &[size, i])).collect();
                if count == 2 {
                    parts.push(self.word(if *shape == TextureShape::Cube { 6 } else { 1 }));
                }
                parts.push(self.result(Code::ImageQueryLevels, word, &[image]));
                for (id, part) in ids.iter().zip(parts) {
                    self.values[id.0 as usize] = Some(part);
                }
                return;
            }
            TextureOp::LoadStorage { texture, at } => {
                let image = self.storage_image(*texture);
                let ty = self.vector_type(Scalar::U32, 2);
                let place = at.map(|v| self.value(v));
                let place = self.result(Code::CompositeConstruct, ty, &place);
                self.result(Code::ImageRead, texel, &[image, place])
            }
            TextureOp::StorageSize { texture } => {
                self.capability(Capability::ImageQuery);
                let image = self.storage_image(*texture);
                let ty = self.vector_type(Scalar::U32, 2);
                let size = self.result(Code::ImageQuerySize, ty, &[image]);
                for (i, id) in (0..).zip(ids) {
                    let part = if i < 2 { self.result(Code::CompositeExtract, word, &[size, i]) } else { self.word(1) };
                    self.values[id.0 as usize] = Some(part);
                }
                return;
            }
        };
        for (i, id) in (0..).zip(ids) {
            let to = self.kernel.scalar(*id);
            let float = self.scalar_type(Scalar::F32);
            let part = self.result(Code::CompositeExtract, float, &[result, i]);
            self.values[id.0 as usize] = Some(self.convert_float(Scalar::F32, to, part));
        }
    }
}
