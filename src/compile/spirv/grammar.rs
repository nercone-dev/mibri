//! The numbers of SPIR-V that Mibri writes, as its specification has them:
//! <https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html>, and for
//! `GlslStd450Op` its extended instructions for GLSL. They were taken from
//! Khronos' grammar by a program, and so should others.

/// The first word of a module.
pub struct Module;

impl Module {
    pub const MAGIC_NUMBER: u32 = 0x07230203;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum AddressingModel {
    PhysicalStorageBuffer64 = 5348,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum BuiltIn {
    Position = 0,
    FragCoord = 15,
    FrontFacing = 17,
    FragDepth = 22,
    NumWorkgroups = 24,
    WorkgroupId = 26,
    LocalInvocationId = 27,
    SubgroupSize = 36,
    NumSubgroups = 38,
    SubgroupId = 40,
    SubgroupLocalInvocationId = 41,
    VertexIndex = 42,
    InstanceIndex = 43,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Capability {
    Shader = 1,
    Float16 = 9,
    Float64 = 10,
    Int64 = 11,
    Int64Atomics = 12,
    Int16 = 22,
    Int8 = 39,
    ImageQuery = 50,
    StorageImageReadWithoutFormat = 55,
    StorageImageWriteWithoutFormat = 56,
    GroupNonUniform = 61,
    GroupNonUniformVote = 62,
    GroupNonUniformArithmetic = 63,
    GroupNonUniformShuffle = 65,
    StorageBuffer16BitAccess = 4433,
    StorageBuffer8BitAccess = 4448,
    DenormPreserve = 4464,
    SignedZeroInfNanPreserve = 4466,
    RoundingModeRTE = 4467,
    ShaderNonUniform = 5301,
    RuntimeDescriptorArray = 5302,
    SampledImageArrayNonUniformIndexing = 5307,
    StorageImageArrayNonUniformIndexing = 5309,
    VulkanMemoryModel = 5345,
    VulkanMemoryModelDeviceScope = 5346,
    PhysicalStorageBufferAddresses = 5347,
    DemoteToHelperInvocation = 5379,
    DotProductInput4x8BitPacked = 6018,
    DotProduct = 6019,
    CooperativeMatrixKHR = 6022,
    FMAKHR = 6030,
    AtomicFloat32AddEXT = 6033,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum CooperativeMatrixLayout {
    RowMajorKHR = 0,
    ColumnMajorKHR = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum CooperativeMatrixUse {
    MatrixAKHR = 0,
    MatrixBKHR = 1,
    MatrixAccumulatorKHR = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Decoration {
    Block = 2,
    ArrayStride = 6,
    BuiltIn = 11,
    Flat = 14,
    Invariant = 18,
    NonWritable = 24,
    Location = 30,
    Component = 31,
    Binding = 33,
    DescriptorSet = 34,
    Offset = 35,
    NoContraction = 42,
    NonUniform = 5300,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Dim {
    Dim2D = 1,
    Dim3D = 2,
    DimCube = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ExecutionMode {
    OriginUpperLeft = 7,
    DepthReplacing = 12,
    LocalSize = 17,
    DenormPreserve = 4459,
    SignedZeroInfNanPreserve = 4461,
    RoundingModeRTE = 4462,
    MaximallyReconvergesKHR = 6023,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ExecutionModel {
    Vertex = 0,
    Fragment = 4,
    GLCompute = 5,
}

/// Instructions of the set `GLSL.std.450`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum GlslStd450Op {
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    Floor = 8,
    Ceil = 9,
    Sqrt = 31,
    InverseSqrt = 32,
    UMin = 38,
    Fma = 50,
    PackHalf2x16 = 58,
    UnpackHalf2x16 = 62,
    FindILsb = 73,
    FindUMsb = 75,
    NMin = 79,
    NMax = 80,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum GroupOperation {
    Reduce = 0,
    InclusiveScan = 1,
    ExclusiveScan = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ImageFormat {
    Unknown = 0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum MemoryModel {
    GLSL450 = 1,
    Vulkan = 3,
}

/// Instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Op {
    Extension = 10,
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
    TypeImage = 25,
    TypeSampler = 26,
    TypeSampledImage = 27,
    TypeArray = 28,
    TypeRuntimeArray = 29,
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
    CompositeConstruct = 80,
    CompositeExtract = 81,
    SampledImage = 86,
    ImageSampleImplicitLod = 87,
    ImageSampleExplicitLod = 88,
    ImageFetch = 95,
    ImageRead = 98,
    ImageWrite = 99,
    ImageQuerySizeLod = 103,
    ImageQuerySize = 104,
    ImageQueryLevels = 106,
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
    UMulExtended = 151,
    SMulExtended = 152,
    LogicalEqual = 164,
    LogicalNotEqual = 165,
    LogicalOr = 166,
    LogicalAnd = 167,
    LogicalNot = 168,
    Select = 169,
    IEqual = 170,
    INotEqual = 171,
    UGreaterThan = 172,
    SGreaterThan = 173,
    UGreaterThanEqual = 174,
    SGreaterThanEqual = 175,
    ULessThan = 176,
    SLessThan = 177,
    ULessThanEqual = 178,
    SLessThanEqual = 179,
    FOrdEqual = 180,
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
    BitFieldSExtract = 202,
    BitFieldUExtract = 203,
    BitReverse = 204,
    BitCount = 205,
    DPdx = 207,
    DPdy = 208,
    ControlBarrier = 224,
    AtomicLoad = 227,
    AtomicStore = 228,
    AtomicExchange = 229,
    AtomicCompareExchange = 230,
    AtomicIAdd = 234,
    AtomicISub = 235,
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
    GroupNonUniformAll = 334,
    GroupNonUniformAny = 335,
    GroupNonUniformShuffle = 345,
    GroupNonUniformIAdd = 349,
    GroupNonUniformFAdd = 350,
    GroupNonUniformIMul = 351,
    GroupNonUniformFMul = 352,
    GroupNonUniformSMin = 353,
    GroupNonUniformUMin = 354,
    GroupNonUniformFMin = 355,
    GroupNonUniformSMax = 356,
    GroupNonUniformUMax = 357,
    GroupNonUniformFMax = 358,
    GroupNonUniformBitwiseAnd = 359,
    GroupNonUniformBitwiseOr = 360,
    GroupNonUniformBitwiseXor = 361,
    FmaKHR = 4427,
    SDot = 4450,
    UDot = 4451,
    TypeCooperativeMatrixKHR = 4456,
    CooperativeMatrixLoadKHR = 4457,
    CooperativeMatrixStoreKHR = 4458,
    CooperativeMatrixMulAddKHR = 4459,
    DemoteToHelperInvocation = 5380,
    AtomicFAddEXT = 6035,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum PackedVectorFormat {
    PackedVectorFormat4x8Bit = 0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Scope {
    Device = 1,
    Workgroup = 2,
    Subgroup = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum StorageClass {
    UniformConstant = 0,
    Input = 1,
    Output = 3,
    Workgroup = 4,
    Function = 7,
    PushConstant = 9,
    PhysicalStorageBuffer = 5349,
}

/// Bits that are combined.
pub struct MemorySemantics;

impl MemorySemantics {
    pub const ACQUIRE_RELEASE: u32 = 0x8;
    pub const UNIFORM_MEMORY: u32 = 0x40;
    pub const WORKGROUP_MEMORY: u32 = 0x100;
    pub const IMAGE_MEMORY: u32 = 0x800;
    pub const MAKE_AVAILABLE: u32 = 0x2000;
    pub const MAKE_VISIBLE: u32 = 0x4000;
}

/// Bits that are combined.
pub struct MemoryAccess;

impl MemoryAccess {
    pub const ALIGNED: u32 = 0x2;
    pub const NON_PRIVATE_POINTER: u32 = 0x20;
}

/// Bits that are combined.
pub struct ImageOperands;

impl ImageOperands {
    pub const LOD: u32 = 0x2;
}
