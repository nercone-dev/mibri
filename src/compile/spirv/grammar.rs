//! The numbers of SPIR-V that Mibri writes, as its specification has them:
//! <https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html>, and for
//! [`Library`] its extended instructions for GLSL.

/// The first words of a module.
#[derive(Debug)]
pub struct Header;

impl Header {
    pub const MAGIC: u32 = 0x0723_0203;
    /// SPIR-V 1.5, which Vulkan 1.2 takes. It has addresses of buffers and what
    /// controls floats without extensions.
    pub const VERSION: u32 = 0x0001_0500;
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum Capability {
    Shader = 1,
    Float64 = 10,
    Int64 = 11,
    Int64Atomics = 12,
    Int16 = 22,
    Int8 = 39,
    StorageBuffer16BitAccess = 4433,
    StorageBuffer8BitAccess = 4448,
    SignedZeroInfNanPreserve = 4466,
    DenormPreserve = 4464,
    RoundingModeRTE = 4467,
    PhysicalStorageBufferAddresses = 5347,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum ExecutionMode {
    LocalSize = 17,
    DenormPreserve = 4459,
    SignedZeroInfNanPreserve = 4461,
    RoundingModeRTE = 4462,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum StorageClass {
    Input = 1,
    Function = 7,
    PushConstant = 9,
    PhysicalStorageBuffer = 5349,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum Decoration {
    Block = 2,
    BuiltIn = 11,
    Offset = 35,
    NoContraction = 42,
}

/// Single numbers that instructions take as words.
#[derive(Debug)]
pub struct Word;

impl Word {
    pub const ADDRESSING_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
    pub const MEMORY_MODEL_GLSL_450: u32 = 1;
    pub const EXECUTION_MODEL_COMPUTE: u32 = 5;
    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    /// The scope of atomic operations: every invocation of the device.
    pub const SCOPE_DEVICE: u32 = 1;
    /// Memory semantics that ask for no order.
    pub const SEMANTICS_NONE: u32 = 0;
    pub const ACCESS_VOLATILE: u32 = 0x1;
    pub const ACCESS_ALIGNED: u32 = 0x2;
    pub const CONTROL_NONE: u32 = 0;
}

/// Instructions.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum Op {
    ExtInstImport = 11,
    ExtInst = 12,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeArray = 28,
    TypeStruct = 30,
    TypePointer = 32,
    TypeFunction = 33,
    ConstantTrue = 41,
    ConstantFalse = 42,
    Constant = 43,
    ConstantNull = 46,
    Function = 54,
    FunctionEnd = 56,
    Variable = 59,
    Load = 61,
    Store = 62,
    AccessChain = 65,
    Decorate = 71,
    MemberDecorate = 72,
    CompositeExtract = 81,
    ConvertFToU = 109,
    ConvertFToS = 110,
    ConvertSToF = 111,
    ConvertUToF = 112,
    UConvert = 113,
    SConvert = 114,
    FConvert = 115,
    ConvertUToPtr = 120,
    Bitcast = 124,
    SNegate = 126,
    FNegate = 127,
    IAdd = 128,
    FAdd = 129,
    ISub = 130,
    FSub = 131,
    IMul = 132,
    FMul = 133,
    UDiv = 134,
    SDiv = 135,
    FDiv = 136,
    UMod = 137,
    LogicalEqual = 164,
    LogicalNotEqual = 165,
    LogicalOr = 166,
    LogicalAnd = 167,
    LogicalNot = 168,
    Select = 169,
    IEqual = 170,
    INotEqual = 171,
    ULessThan = 176,
    SLessThan = 177,
    ULessThanEqual = 178,
    SLessThanEqual = 179,
    FOrdEqual = 180,
    FUnordEqual = 181,
    FUnordNotEqual = 183,
    FOrdLessThan = 184,
    FOrdGreaterThan = 186,
    FOrdLessThanEqual = 188,
    FOrdGreaterThanEqual = 190,
    ShiftRightLogical = 194,
    ShiftRightArithmetic = 195,
    ShiftLeftLogical = 196,
    BitwiseOr = 197,
    BitwiseXor = 198,
    BitwiseAnd = 199,
    Not = 200,
    BitCount = 205,
    AtomicExchange = 229,
    AtomicCompareExchange = 230,
    AtomicIAdd = 234,
    AtomicSMin = 236,
    AtomicUMin = 237,
    AtomicSMax = 238,
    AtomicUMax = 239,
    AtomicAnd = 240,
    AtomicOr = 241,
    AtomicXor = 242,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Return = 253,
    Unreachable = 255,
}

/// Instructions of the set `GLSL.std.450`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum Library {
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    Floor = 8,
    Ceil = 9,
    Sqrt = 31,
    UMin = 38,
    FindILsb = 73,
    FindUMsb = 75,
}

impl Library {
    pub const NAME: &'static str = "GLSL.std.450";
}
