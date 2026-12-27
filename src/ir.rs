//! The intermediate representation every kernel is built into and every
//! backend compiles from.
//!
//! A [`Kernel`] is a tree of structured statements over scalar values. Values
//! are assigned once; what changes over time lives in [`Local`] variables,
//! shared (workgroup) arrays and buffers. Vectors and structures exist only in
//! the kernel language: here they are already split into scalars, which is what
//! every target computes with.

mod builder;
mod evaluate;
mod optimize;
mod validate;

pub use builder::{Builder, Target, TextureModel, TileShape};
pub use optimize::Optimizer;
pub use validate::Validator;

use std::hash::{Hash, Hasher};

/// The type of one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
}

impl Scalar {
    /// The unsigned integer of the same size, for an integer.
    pub const fn unsigned(self) -> Self {
        match self {
            Self::I8 => Self::U8,
            Self::I16 => Self::U16,
            Self::I32 => Self::U32,
            Self::I64 => Self::U64,
            other => other,
        }
    }

    /// Bytes one element takes in a buffer. A `Bool` cannot be in a buffer.
    pub const fn size(self) -> u32 {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub const fn bits(self) -> u32 {
        self.size() * 8
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub const fn is_integer(self) -> bool {
        !self.is_float() && !matches!(self, Self::Bool)
    }
}

/// A value, assigned exactly once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueID(pub u32);

/// A variable (or array of them) private to an invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalID(pub u32);

/// An array shared by a workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedID(pub u32);

/// A matrix tile variable, held across the lanes of a subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileID(pub u32);

/// A constant, as the bits of its type (floats as their IEEE encoding,
/// integers sign- or zero-extended to 64 bits, booleans as 0 or 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Constant {
    pub scalar: Scalar,
    pub bits: u64,
}

impl Constant {
    pub const fn u32(value: u32) -> Self {
        Self { scalar: Scalar::U32, bits: value as u64 }
    }

    pub const fn bool(value: bool) -> Self {
        Self { scalar: Scalar::Bool, bits: value as u64 }
    }

    /// The value as `f64`, for a float constant.
    pub fn as_f64(self) -> Option<f64> {
        match self.scalar {
            Scalar::F16 => Some(half::f16::from_bits(self.bits as u16).to_f64()),
            Scalar::F32 => Some(f32::from_bits(self.bits as u32) as f64),
            Scalar::F64 => Some(f64::from_bits(self.bits)),
            _ => None,
        }
    }

    pub fn float(scalar: Scalar, value: f64) -> Self {
        let bits = match scalar {
            Scalar::F16 => Self::nearest_half(value).to_bits() as u64,
            Scalar::F32 => (value as f32).to_bits() as u64,
            Scalar::F64 => value.to_bits(),
            _ => unreachable!("{scalar:?} is not a float type"),
        };
        Self { scalar, bits }
    }

    /// The nearest `f16`. What the `half` crate does goes by way of `f32` and
    /// may round twice; here the `f32` keeps in its last bit that something
    /// was lost.
    pub fn nearest_half(value: f64) -> half::f16 {
        let near = value as f32;
        let (size, whole) = ((near as f64).abs(), value.abs());
        let bits = match size.partial_cmp(&whole) {
            Some(std::cmp::Ordering::Greater) => (near.to_bits() - 1) | 1,
            Some(std::cmp::Ordering::Less) => near.to_bits() | 1,
            _ => near.to_bits(),
        };
        half::f16::from_f32(f32::from_bits(bits))
    }

    /// An integer constant wrapped to the width of its type.
    pub fn integer(scalar: Scalar, value: i128) -> Self {
        let bits = match scalar {
            Scalar::I8 => value as i8 as i64 as u64,
            Scalar::U8 => value as u8 as u64,
            Scalar::I16 => value as i16 as i64 as u64,
            Scalar::U16 => value as u16 as u64,
            Scalar::I32 => value as i32 as i64 as u64,
            Scalar::U32 => value as u32 as u64,
            Scalar::I64 | Scalar::U64 => value as u64,
            _ => unreachable!("{scalar:?} is not an integer type"),
        };
        Self { scalar, bits }
    }

    /// The value as an integer, for an integer constant.
    pub fn as_integer(self) -> Option<i128> {
        match self.scalar {
            s if s.is_signed() => Some(self.bits as i64 as i128),
            s if s.is_integer() => Some(self.bits as i128),
            _ => None,
        }
    }
}

/// What the hardware tells an invocation about itself. All are `u32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    /// Position of the invocation in its workgroup, per axis.
    LocalID(u8),
    /// Position of the workgroup in the dispatch, per axis.
    GroupID(u8),
    /// Workgroups in the dispatch, per axis.
    GroupCount(u8),
    /// Lane of the invocation in its subgroup.
    Lane,
    /// Lanes in a subgroup.
    SubgroupSize,
    /// Index of the subgroup in its workgroup.
    SubgroupID,
    /// Subgroups in the workgroup.
    SubgroupCount,
    /// Vertex shaders: the vertex, after the index buffer.
    VertexIndex,
    /// Vertex shaders: the instance, a number of the range that is drawn.
    InstanceIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// Integers wrap.
    Neg,
    /// Bitwise for integers, logical for booleans.
    Not,
    /// Integers wrap at the minimum.
    Abs,
    Floor,
    Ceil,
    /// To the nearest integer, ties to even.
    Round,
    Trunc,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Ln,
    Log2,
    Sin,
    Cos,
    Tanh,
    CountOnes,
    LeadingZeros,
    TrailingZeros,
    ReverseBits,
    /// Fragment shaders: the difference to the horizontal neighbour.
    DerivativeX,
    /// Fragment shaders: the difference to the vertical neighbour.
    DerivativeY,
}

impl UnaryOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::Neg | Self::Abs => !matches!(scalar, Scalar::Bool),
            Self::Not => !scalar.is_float(),
            Self::Floor | Self::Ceil | Self::Round | Self::Trunc | Self::Sqrt | Self::Rsqrt => scalar.is_float(),
            Self::Exp | Self::Exp2 | Self::Ln | Self::Log2 | Self::Sin | Self::Cos | Self::Tanh => {
                matches!(scalar, Scalar::F32)
            }
            Self::CountOnes | Self::LeadingZeros | Self::TrailingZeros | Self::ReverseBits => scalar.is_integer(),
            Self::DerivativeX | Self::DerivativeY => matches!(scalar, Scalar::F16 | Scalar::F32),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    /// The builder never emits an integer division that could trap.
    Div,
    Rem,
    /// For floats, a NaN operand loses against a number.
    Min,
    Max,
    And,
    Or,
    Xor,
    /// Shift amounts are smaller than the width: the builder masks them.
    Shl,
    Shr,
    Pow,
    Atan2,
    /// The high half of the full product of two 32-bit integers.
    MulHigh,
}

impl BinaryOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Rem | Self::Min | Self::Max => {
                !matches!(scalar, Scalar::Bool)
            }
            Self::And | Self::Or | Self::Xor => !scalar.is_float(),
            Self::Shl | Self::Shr => scalar.is_integer(),
            Self::Pow | Self::Atan2 => matches!(scalar, Scalar::F32),
            Self::MulHigh => matches!(scalar, Scalar::I32 | Scalar::U32),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubgroupOp {
    Add,
    Mul,
    Min,
    Max,
    And,
    Or,
    Xor,
    /// The sum over lower lanes, without this one.
    ExclusiveAdd,
    /// The sum over lower lanes and this one.
    InclusiveAdd,
}

impl SubgroupOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::And | Self::Or | Self::Xor => scalar.is_integer(),
            _ => !matches!(scalar, Scalar::Bool),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Load,
    Store,
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
}

/// Where a buffer's memory comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Root {
    /// A buffer parameter, by its index in [`Kernel::parameters`].
    Parameter(u32),
    /// A device address, a `U64` value.
    Pointer(ValueID),
}

/// A place in a buffer:
/// `root + (base + index) * stride + offset` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Address {
    pub root: Root,
    /// Elements skipped before `index`, a `U64` value.
    pub base: Option<ValueID>,
    /// A `U32` value.
    pub index: ValueID,
    pub stride: u32,
    pub offset: u32,
    /// Number of elements `index` must stay below, a `U32` value. Beyond it a
    /// load gives zero and a store does nothing. Element 0 always exists.
    pub bound: Option<ValueID>,
}

/// Memory that invocations share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryPlace {
    Buffer(Address),
    Shared { id: SharedID, index: ValueID },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Constant(Constant),
    Builtin(Builtin),
    /// A scalar in the argument block, at this byte offset.
    Argument(u32),
    Unary(UnaryOp, ValueID),
    Binary(BinaryOp, ValueID, ValueID),
    Compare(CompareOp, ValueID, ValueID),
    Select(ValueID, ValueID, ValueID),
    /// `a * b + c`, rounded once.
    Fma(ValueID, ValueID, ValueID),
    /// Converts to the type of the result as Rust's `as` does: float to
    /// integer saturates and turns NaN into zero.
    Cast(ValueID),
    /// The same bits as another type of the same size.
    Bitcast(ValueID),
    /// Dot product of four signed (or unsigned) bytes packed in two `U32`.
    Dot4 {
        signed: bool,
        a: ValueID,
        b: ValueID,
    },
    Load(Address),
    LoadLocal {
        id: LocalID,
        index: Option<ValueID>,
    },
    LoadShared {
        id: SharedID,
        index: ValueID,
    },
    /// The device address of a buffer parameter.
    AddressOf(u32),
    Subgroup(SubgroupOp, ValueID),
    /// The value of another lane, which must be active.
    Shuffle(ValueID, ValueID),
    /// Whether any active lane has true.
    Any(ValueID),
    /// Whether all active lanes have true.
    All(ValueID),
    /// Gives the value before the operation. `Store` gives nothing useful.
    Atomic {
        op: AtomicOp,
        place: MemoryPlace,
        value: ValueID,
    },
    /// Gives the value before; it was exchanged if it equals `expected`.
    CompareExchange {
        place: MemoryPlace,
        expected: ValueID,
        value: ValueID,
    },
}

impl Op {
    /// Whether the result depends on nothing but the operands, so that the
    /// operation can be moved, merged or dropped.
    pub fn is_pure(&self) -> bool {
        match self {
            Self::Load(_)
            | Self::LoadLocal { .. }
            | Self::LoadShared { .. }
            | Self::Subgroup(..)
            | Self::Shuffle(..)
            | Self::Any(_)
            | Self::All(_)
            | Self::Atomic { .. }
            | Self::CompareExchange { .. } => false,
            Self::Unary(op, _) => !matches!(op, UnaryOp::DerivativeX | UnaryOp::DerivativeY),
            _ => true,
        }
    }

    /// Whether dropping the operation changes nothing else.
    pub fn is_removable(&self) -> bool {
        !matches!(self, Self::Atomic { .. } | Self::CompareExchange { .. })
    }

    /// Calls `f` on every operand, which it may replace.
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Constant(_) | Self::Builtin(_) | Self::Argument(_) | Self::AddressOf(_) => {}
            Self::Unary(_, a)
            | Self::Cast(a)
            | Self::Bitcast(a)
            | Self::Subgroup(_, a)
            | Self::Any(a)
            | Self::All(a) => f(a),
            Self::Binary(_, a, b) | Self::Compare(_, a, b) | Self::Shuffle(a, b) | Self::Dot4 { a, b, .. } => {
                f(a);
                f(b);
            }
            Self::Select(a, b, c) | Self::Fma(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            Self::Load(address) => address.operands(f),
            Self::LoadLocal { index, .. } => {
                if let Some(index) = index {
                    f(index);
                }
            }
            Self::LoadShared { index, .. } => f(index),
            Self::Atomic { place, value, .. } => {
                place.operands(f);
                f(value);
            }
            Self::CompareExchange { place, expected, value } => {
                place.operands(f);
                f(expected);
                f(value);
            }
        }
    }
}

impl Address {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        if let Root::Pointer(pointer) = &mut self.root {
            f(pointer);
        }
        if let Some(base) = &mut self.base {
            f(base);
        }
        f(&mut self.index);
        if let Some(bound) = &mut self.bound {
            f(bound);
        }
    }
}

impl MemoryPlace {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Buffer(address) => address.operands(f),
            Self::Shared { index, .. } => f(index),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureShape {
    D2,
    D2Array,
    D3,
    Cube,
}

impl TextureShape {
    /// Coordinates a sample takes, without the array layer.
    pub const fn coordinates(self) -> usize {
        match self {
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube => 3,
        }
    }

    pub const fn is_array(self) -> bool {
        matches!(self, Self::D2Array)
    }
}

/// How the mip level of a sample is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelOfDetail {
    /// From the derivatives of the coordinates; fragment shaders only.
    Automatic,
    Level(ValueID),
}

/// Texture access. Handles are `U64` values taken from the argument block or
/// from memory. Integer coordinates and layers are `U32`, others `F32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureOp {
    Sample {
        texture: ValueID,
        sampler: ValueID,
        shape: TextureShape,
        at: [ValueID; 3],
        layer: ValueID,
        level: LevelOfDetail,
    },
    /// One texel, which must exist.
    Load { texture: ValueID, shape: TextureShape, at: [ValueID; 3], level: ValueID },
    /// Width, height, depth or layers, and levels, as `U32`.
    Size { texture: ValueID, shape: TextureShape },
    /// One texel of a storage texture, which must exist.
    LoadStorage { texture: ValueID, at: [ValueID; 2] },
    /// Width and height of a storage texture, as `U32`.
    StorageSize { texture: ValueID },
}

impl TextureOp {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Sample { texture, sampler, at, layer, level, .. } => {
                f(texture);
                f(sampler);
                at.iter_mut().for_each(&mut *f);
                f(layer);
                if let LevelOfDetail::Level(level) = level {
                    f(level);
                }
            }
            Self::Load { texture, at, level, .. } => {
                f(texture);
                at.iter_mut().for_each(&mut *f);
                f(level);
            }
            Self::Size { texture, .. } | Self::StorageSize { texture } => f(texture),
            Self::LoadStorage { texture, at } => {
                f(texture);
                at.iter_mut().for_each(&mut *f);
            }
        }
    }
}

/// What a tile is in a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileUse {
    A,
    B,
    Accumulator,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Statement {
    Let(ValueID, Op),
    Texture([ValueID; 4], TextureOp),
    /// Writes one texel of a storage texture, which must exist.
    StoreTexture {
        texture: ValueID,
        at: [ValueID; 2],
        value: [ValueID; 4],
    },
    Store {
        address: Address,
        value: ValueID,
    },
    StoreLocal {
        id: LocalID,
        index: Option<ValueID>,
        value: ValueID,
    },
    StoreShared {
        id: SharedID,
        index: ValueID,
        value: ValueID,
    },
    If {
        condition: ValueID,
        then: Block,
        otherwise: Block,
    },
    /// `index` counts from `start` up to, not including, `end`.
    For {
        index: ValueID,
        start: ValueID,
        end: ValueID,
        body: Block,
    },
    /// Evaluates `head`, stops if `condition` is false, runs `body`, repeats.
    While {
        head: Block,
        condition: ValueID,
        body: Block,
    },
    Break,
    Continue,
    /// Ends the invocation.
    Return,
    /// Keeps a fragment shader from writing its pixel, but does not end it: the
    /// neighbours may still ask how its values change.
    Discard,
    /// Waits for the workgroup and makes its writes visible to it.
    Barrier,
    TileZero(TileID),
    /// Rows, or columns if it is transposed, are `stride` elements apart,
    /// starting at the place.
    TileLoad {
        tile: TileID,
        place: MemoryPlace,
        stride: ValueID,
        transposed: bool,
    },
    TileStore {
        tile: TileID,
        place: MemoryPlace,
        stride: ValueID,
        transposed: bool,
    },
    /// `accumulator += a * b`
    TileMultiply {
        accumulator: TileID,
        a: TileID,
        b: TileID,
    },
}

impl Statement {
    /// Calls `f` on every operand of this statement itself, not of the blocks
    /// inside it.
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Let(_, op) => op.operands(f),
            Self::Texture(_, op) => op.operands(f),
            Self::StoreTexture { texture, at, value } => {
                f(texture);
                at.iter_mut().for_each(&mut *f);
                value.iter_mut().for_each(&mut *f);
            }
            Self::Store { address, value } => {
                address.operands(f);
                f(value);
            }
            Self::StoreLocal { index, value, .. } => {
                if let Some(index) = index {
                    f(index);
                }
                f(value);
            }
            Self::StoreShared { index, value, .. } => {
                f(index);
                f(value);
            }
            Self::If { condition, .. } => f(condition),
            // The condition of a `While` is used at the end of its head.
            Self::While { .. } => {}
            Self::For { start, end, .. } => {
                f(start);
                f(end);
            }
            Self::TileLoad { place, stride, .. } | Self::TileStore { place, stride, .. } => {
                place.operands(f);
                f(stride);
            }
            Self::Break
            | Self::Continue
            | Self::Return
            | Self::Discard
            | Self::Barrier
            | Self::TileZero(_)
            | Self::TileMultiply { .. } => {}
        }
    }

    /// The operands of this statement itself.
    pub fn collect_operands(&self, out: &mut Vec<ValueID>) {
        let mut copy = match self {
            // Their blocks need no copy.
            Self::If { condition, .. } => Self::If { condition: *condition, then: Vec::new(), otherwise: Vec::new() },
            Self::For { index, start, end, .. } => {
                Self::For { index: *index, start: *start, end: *end, body: Vec::new() }
            }
            Self::While { .. } => return,
            other => other.clone(),
        };
        copy.operands(&mut |v| out.push(*v));
    }

    /// The blocks directly inside this statement.
    pub fn blocks(&self) -> [Option<&Block>; 2] {
        match self {
            Self::If { then, otherwise, .. } => [Some(then), Some(otherwise)],
            Self::For { body, .. } => [Some(body), None],
            Self::While { head, body, .. } => [Some(head), Some(body)],
            _ => [None, None],
        }
    }

    /// Whether `test` holds for this statement or any inside it.
    pub fn contains(&self, test: &dyn Fn(&Statement) -> bool) -> bool {
        test(self) || self.blocks().into_iter().flatten().any(|block| block.iter().any(|s| s.contains(test)))
    }
}

pub type Block = Vec<Statement>;

/// A variable or array private to an invocation. Variables are zero at the
/// start, the contents of arrays undefined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Local {
    pub scalar: Scalar,
    /// `None` for a plain variable.
    pub length: Option<u32>,
}

/// An array shared by a workgroup. Its contents are undefined at the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shared {
    pub scalar: Scalar,
    pub length: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    /// The product it belongs to.
    pub shape: TileShape,
    pub role: TileUse,
}

impl Tile {
    pub const fn scalar(&self) -> Scalar {
        match self.role {
            TileUse::A => self.shape.a,
            TileUse::B => self.shape.b,
            TileUse::Accumulator => self.shape.accumulator,
        }
    }

    pub const fn rows(&self) -> u32 {
        match self.role {
            TileUse::A | TileUse::Accumulator => self.shape.rows,
            TileUse::B => self.shape.inner,
        }
    }

    pub const fn columns(&self) -> u32 {
        match self.role {
            TileUse::A => self.shape.inner,
            TileUse::B | TileUse::Accumulator => self.shape.columns,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    ReadWrite,
}

/// One entry of the argument block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Parameter {
    /// 16 bytes at `offset`: the device address (`U64`), the number of
    /// elements (`U32`, saturated) of `element` bytes, whose addresses are
    /// multiples of `align`, and four bytes of padding.
    Buffer { offset: u32, element: u32, align: u32, access: Access },
    /// Plain data of `size` bytes.
    Data { offset: u32, size: u32, align: u32 },
    /// A `U64` texture or sampler handle.
    Handle { offset: u32, kind: HandleKind },
}

impl Parameter {
    /// Where it starts in the argument block.
    pub fn offset(&self) -> u32 {
        match *self {
            Self::Buffer { offset, .. } | Self::Data { offset, .. } | Self::Handle { offset, .. } => offset,
        }
    }

    /// Bytes it takes in the argument block.
    pub fn size(&self) -> u32 {
        match *self {
            Self::Buffer { .. } => 16,
            Self::Data { size, .. } => size,
            Self::Handle { .. } => 8,
        }
    }

    /// The same parameter in an argument block that has `end` bytes already.
    pub fn after(self, end: u32) -> Self {
        match self {
            Self::Buffer { element, align, access, .. } => {
                Self::Buffer { offset: end.next_multiple_of(8), element, align, access }
            }
            Self::Data { size, align, .. } => Self::Data { offset: end.next_multiple_of(align), size, align },
            Self::Handle { kind, .. } => Self::Handle { offset: end.next_multiple_of(8), kind },
        }
    }
}

/// What a handle leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandleKind {
    Texture(TextureShape),
    /// A texture kernels write to.
    Storage,
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Compute,
    Vertex,
    Fragment,
}

/// How a value travels from the vertex to the fragment shader: floats are
/// interpolated with perspective, other types are taken from the first vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Varying {
    pub scalar: Scalar,
}

/// Inputs and outputs of the rendering stages. All of them are locals that are
/// written before or read after the body.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Interface {
    /// Vertex: the clip-space position.
    pub position: Option<[LocalID; 4]>,
    /// Vertex: outputs. Fragment: inputs.
    pub varyings: Vec<(LocalID, Varying)>,
    /// Fragment: pixel position (centre at .5), depth and 1/w.
    pub fragment_position: Option<[LocalID; 4]>,
    /// Fragment: whether the triangle faces the viewer, as `Bool`.
    pub front_facing: Option<LocalID>,
    /// Fragment: colours, one per target.
    pub colors: Vec<[LocalID; 4]>,
    /// Fragment: a depth that replaces the interpolated one.
    pub depth: Option<LocalID>,
}

/// A compiled-to-be function: a compute kernel or a shader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub name: String,
    pub stage: Stage,
    pub workgroup: [u32; 3],
    pub parameters: Vec<Parameter>,
    /// Bytes of the argument block, a multiple of 16.
    pub argument_size: u32,
    /// The type of every value.
    pub values: Vec<Scalar>,
    pub locals: Vec<Local>,
    pub shared: Vec<Shared>,
    pub tiles: Vec<Tile>,
    pub interface: Interface,
    /// Whether lanes or invocations work together, which they can only do if
    /// all of them take part.
    pub collective: bool,
    pub body: Block,
}

/// The name does not count: it changes nothing.
impl Hash for Kernel {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let Self {
            name: _,
            stage,
            workgroup: [x, y, z],
            parameters,
            argument_size,
            values,
            locals,
            shared,
            tiles,
            interface,
            collective,
            body,
        } = self;
        // (Not as an array: numbers in a row are hashed as the machine holds them.)
        (stage, x, y, z, argument_size, collective).hash(state);
        (parameters, values, locals, shared, tiles, interface, body).hash(state);
    }
}

impl Kernel {
    /// Bytes at the start of every argument block, as `U32`: the size of the
    /// dispatch in invocations (three), whether the device reads it from
    /// memory, the first workgroup of this part of the dispatch (three), and
    /// one that is not used.
    pub const HEADER: u32 = 32;

    pub fn scalar(&self, value: ValueID) -> Scalar {
        self.values[value.0 as usize]
    }

    /// Whether any statement satisfies `test`.
    pub fn contains(&self, test: &dyn Fn(&Statement) -> bool) -> bool {
        self.body.iter().any(|s| s.contains(test))
    }

    /// Whether any operation satisfies `test`.
    pub fn uses(&self, test: &dyn Fn(&Op) -> bool) -> bool {
        self.contains(&|s| matches!(s, Statement::Let(_, op) if test(op)))
    }

    /// The constant a value is, by value index.
    pub fn constants(&self) -> Vec<Option<Constant>> {
        fn collect(block: &Block, out: &mut Vec<Option<Constant>>) {
            for statement in block {
                if let Statement::Let(id, Op::Constant(constant)) = statement {
                    out[id.0 as usize] = Some(*constant);
                }
                statement.blocks().into_iter().flatten().for_each(|b| collect(b, out));
            }
        }
        let mut out = vec![None; self.values.len()];
        collect(&self.body, &mut out);
        out
    }

    /// Whether the body assigns a value, by value index. Values that were found
    /// to be of no use are still numbered.
    pub fn assigned(&self) -> Vec<bool> {
        fn collect(block: &Block, out: &mut Vec<bool>) {
            for statement in block {
                match statement {
                    Statement::Let(id, _) | Statement::For { index: id, .. } => out[id.0 as usize] = true,
                    Statement::Texture(ids, _) => ids.iter().for_each(|id| out[id.0 as usize] = true),
                    _ => {}
                }
                statement.blocks().into_iter().flatten().for_each(|b| collect(b, out));
            }
        }
        let mut out = vec![false; self.values.len()];
        collect(&self.body, &mut out);
        out
    }

    /// Bytes of shared memory a workgroup needs.
    pub fn shared_size(&self) -> u64 {
        self.shared.iter().map(|s| (s.length as u64 * s.scalar.size() as u64).next_multiple_of(16)).sum()
    }

    /// Bytes of the private arrays of an invocation.
    pub fn private_size(&self) -> u64 {
        self.locals.iter().filter_map(|l| Some(l.length? as u64 * l.scalar.size().max(4) as u64)).sum()
    }
}
