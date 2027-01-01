use super::grammar::{Capability, Decoration, ExecutionMode, Header, Library, Op, StorageClass, Word};
use std::collections::{BTreeSet, HashMap};

/// Instructions as words, one after the other.
#[derive(Clone, Default, Debug)]
pub struct Instructions(pub Vec<u32>);

impl Instructions {
    pub fn push(&mut self, op: Op, operands: &[u32]) {
        self.0.push((operands.len() as u32 + 1) << 16 | op as u32);
        self.0.extend_from_slice(operands);
    }

    /// Text as the words of an operand: its bytes, a zero, and zeros up to a whole
    /// word.
    pub fn text(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.resize(bytes.len() / 4 * 4 + 4, 0);
        bytes.as_chunks().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }
}

/// A type of a module. Types inside of others are named by their numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Type {
    Void,
    Bool,
    /// Without a sign: instructions say themselves whether they read one.
    Integer(u32),
    Float(u32),
    /// Three `u32`.
    Vector,
    Array {
        element: u32,
        length: u32,
    },
    /// A block with one member at offset 0.
    Block(u32),
    Pointer(StorageClass, u32),
    /// A function without parameters that gives nothing.
    Function,
}

/// A module with one function, the entry point, that is being put together.
///
/// What it declares depends on what is asked of it alone, in the order of the
/// asking: the same use gives the same words.
#[derive(Debug)]
pub struct Module {
    /// The last number that was given out.
    last: u32,
    capabilities: BTreeSet<Capability>,
    modes: BTreeSet<(ExecutionMode, u32)>,
    /// The variables that the entry point uses.
    interface: Vec<u32>,
    decorations: Instructions,
    /// Types, constants and variables outside of the function.
    globals: Instructions,
    types: HashMap<Type, u32>,
    constants: HashMap<(u32, u64), u32>,
    /// The constants whose bits are all zero, by their type.
    zeros: HashMap<u32, u32>,
    library: u32,
    function: u32,
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}

impl Module {
    /// The invocations of a workgroup, which lie along x.
    pub const GROUP: u32 = 64;

    pub fn new() -> Self {
        let capabilities = [Capability::Shader, Capability::PhysicalStorageBufferAddresses].into();
        Self {
            last: 2,
            capabilities,
            modes: BTreeSet::new(),
            interface: Vec::new(),
            decorations: Instructions::default(),
            globals: Instructions::default(),
            types: HashMap::new(),
            constants: HashMap::new(),
            zeros: HashMap::new(),
            library: 1,
            function: 2,
        }
    }

    /// A new number for a result.
    pub fn id(&mut self) -> u32 {
        self.last += 1;
        self.last
    }

    /// The number of a type, which is declared when it is first asked for.
    pub fn type_id(&mut self, ty: Type) -> u32 {
        if let Some(id) = self.types.get(&ty) {
            return *id;
        }
        let word = |module: &mut Self| module.type_id(Type::Integer(32));
        let operands = match ty {
            Type::Void | Type::Bool => Vec::new(),
            Type::Integer(bits) => vec![bits, 0],
            Type::Float(bits) => vec![bits],
            Type::Vector => vec![word(self), 3],
            Type::Array { element, length } => {
                let word = word(self);
                vec![element, self.constant(word, length as u64)]
            }
            Type::Block(member) => vec![member],
            Type::Pointer(class, pointee) => vec![class as u32, pointee],
            Type::Function => vec![self.type_id(Type::Void)],
        };
        let op = match ty {
            Type::Void => Op::TypeVoid,
            Type::Bool => Op::TypeBool,
            Type::Integer(_) => Op::TypeInt,
            Type::Float(_) => Op::TypeFloat,
            Type::Vector => Op::TypeVector,
            Type::Array { .. } => Op::TypeArray,
            Type::Block(_) => Op::TypeStruct,
            Type::Pointer(..) => Op::TypePointer,
            Type::Function => Op::TypeFunction,
        };
        let id = self.id();
        self.globals.push(op, &[vec![id], operands].concat());
        self.types.insert(ty, id);
        self.needs(ty, id);
        id
    }

    /// Declares what a type takes besides itself.
    fn needs(&mut self, ty: Type, id: u32) {
        match ty {
            Type::Integer(8) => _ = self.capabilities.insert(Capability::Int8),
            Type::Integer(16) => _ = self.capabilities.insert(Capability::Int16),
            Type::Integer(64) => _ = self.capabilities.insert(Capability::Int64),
            Type::Float(bits) => {
                if bits == 64 {
                    self.capabilities.insert(Capability::Float64);
                    // Devices on which only floats of 32 bits can differ from the
                    // others want those of 16 and 64 bits rounded in one way.
                    self.modes.insert((ExecutionMode::RoundingModeRTE, 16));
                }
                // Without these a device may round to either side, and take
                // every float for a number.
                self.capabilities.extend([Capability::RoundingModeRTE, Capability::SignedZeroInfNanPreserve]);
                self.modes.extend(
                    [ExecutionMode::RoundingModeRTE, ExecutionMode::SignedZeroInfNanPreserve].map(|mode| (mode, bits)),
                );
            }
            Type::Block(_) => {
                self.decorate(id, Decoration::Block, &[]);
                self.decorations.push(Op::MemberDecorate, &[id, 0, Decoration::Offset as u32, 0]);
            }
            Type::Pointer(StorageClass::PhysicalStorageBuffer, pointee) => {
                let narrow = [(8, Capability::StorageBuffer8BitAccess), (16, Capability::StorageBuffer16BitAccess)];
                for (bits, capability) in narrow {
                    if self.types.get(&Type::Integer(bits)) == Some(&pointee) {
                        self.capabilities.insert(capability);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn capability(&mut self, capability: Capability) {
        self.capabilities.insert(capability);
    }

    pub fn decorate(&mut self, id: u32, decoration: Decoration, operands: &[u32]) {
        self.decorations.push(Op::Decorate, &[&[id, decoration as u32], operands].concat());
    }

    /// A constant of a scalar type with these bits, which are zero above the type.
    pub fn constant(&mut self, ty: u32, bits: u64) -> u32 {
        if let Some(id) = self.constants.get(&(ty, bits)) {
            return *id;
        }
        let id = self.id();
        let (low, high) = (bits as u32, (bits >> 32) as u32);
        let wide = [Type::Integer(64), Type::Float(64)].iter().any(|wide| self.types.get(wide) == Some(&ty));
        match (self.types.get(&Type::Bool) == Some(&ty), wide) {
            (true, _) if bits == 0 => self.globals.push(Op::ConstantFalse, &[ty, id]),
            (true, _) => self.globals.push(Op::ConstantTrue, &[ty, id]),
            (false, true) => self.globals.push(Op::Constant, &[ty, id, low, high]),
            (false, false) => self.globals.push(Op::Constant, &[ty, id, low]),
        }
        self.constants.insert((ty, bits), id);
        id
    }

    /// A variable that the entry point gets from outside.
    pub fn variable(&mut self, class: StorageClass, ty: u32) -> u32 {
        let pointer = self.type_id(Type::Pointer(class, ty));
        let id = self.id();
        self.globals.push(Op::Variable, &[pointer, id, class as u32]);
        self.interface.push(id);
        id
    }

    /// The number of a constant of any type whose bits are all zero.
    pub fn zero(&mut self, ty: u32) -> u32 {
        if let Some(id) = self.zeros.get(&ty) {
            return *id;
        }
        let id = self.id();
        self.globals.push(Op::ConstantNull, &[ty, id]);
        self.zeros.insert(ty, id);
        id
    }

    /// The number of the set of instructions that [`Library`] names.
    pub fn library(&self) -> u32 {
        self.library
    }

    /// Adds what one device wants to be told about floats to a finished module: the
    /// `modes`, each for floats of as many bits. A module without floats stays as it
    /// is.
    pub fn declare(words: &mut Vec<u32>, modes: &[(ExecutionMode, u32)]) {
        const HEADER: usize = 5;
        let (mut at, mut known, mut function) = (HEADER, Vec::new(), 0);
        // Capabilities come first, and the modes stand before everything that is
        // made of types.
        let mut end = None;
        while let Some(word) = words.get(at).copied() {
            let (op, length) = (word & 0xffff, (word >> 16) as usize);
            let operands = words.get(at + 1..at + length).unwrap_or_default();
            if op == Op::ExecutionMode as u32
                && let [target, mode, ..] = operands
            {
                function = *target;
                known.push((*mode, operands.get(2).copied()));
                end = Some(at + length);
            } else if end.is_some() || length == 0 {
                break;
            }
            at += length;
        }
        let floats = known.iter().any(|(mode, _)| *mode == ExecutionMode::RoundingModeRTE as u32);
        let Some(end) = end.filter(|_| floats) else { return };
        let (mut added, mut capabilities) = (Instructions::default(), Instructions::default());
        for (mode, bits) in modes.iter().filter(|(mode, bits)| !known.contains(&(*mode as u32, Some(*bits)))) {
            added.push(Op::ExecutionMode, &[function, *mode as u32, *bits]);
            if *mode == ExecutionMode::DenormPreserve {
                capabilities.push(Op::Capability, &[Capability::DenormPreserve as u32]);
            }
        }
        words.splice(end..end, added.0);
        words.splice(HEADER..HEADER, capabilities.0);
    }

    /// Whether words can be a module: they begin with the number that all have.
    pub fn is_module(words: &[u32]) -> bool {
        words.first() == Some(&Header::MAGIC)
    }

    /// The words of the module, whose function has these instructions after its
    /// first label.
    pub fn finish(mut self, body: &Instructions) -> Vec<u32> {
        let (void, signature) = (self.type_id(Type::Void), self.type_id(Type::Function));
        let label = self.id();
        let mut out = Instructions(vec![Header::MAGIC, Header::VERSION, 0, self.last + 1, 0]);
        for capability in &self.capabilities {
            out.push(Op::Capability, &[*capability as u32]);
        }
        out.push(Op::ExtInstImport, &[vec![self.library], Instructions::text(Library::NAME)].concat());
        out.push(Op::MemoryModel, &[Word::ADDRESSING_PHYSICAL_STORAGE_BUFFER_64, Word::MEMORY_MODEL_GLSL_450]);
        let entry = [vec![Word::EXECUTION_MODEL_COMPUTE, self.function], Instructions::text("main"), self.interface];
        out.push(Op::EntryPoint, &entry.concat());
        out.push(Op::ExecutionMode, &[self.function, ExecutionMode::LocalSize as u32, Self::GROUP, 1, 1]);
        for (mode, bits) in &self.modes {
            out.push(Op::ExecutionMode, &[self.function, *mode as u32, *bits]);
        }
        out.0.extend(self.decorations.0);
        out.0.extend(self.globals.0);
        out.push(Op::Function, &[void, self.function, Word::CONTROL_NONE, signature]);
        out.push(Op::Label, &[label]);
        out.0.extend(&body.0);
        out.push(Op::FunctionEnd, &[]);
        out.0
    }
}
