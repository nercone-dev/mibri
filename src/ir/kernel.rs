//! A kernel and what it declares.

use super::builder::TileShape;
use super::operation::{Op, TextureShape};
use super::scalar::{Constant, Scalar};
use super::statement::{Statement, TileUse};
use super::{Block, LocalID, ValueID};
use std::hash::{Hash, Hasher};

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

impl Interface {
    /// Every variable of it.
    pub fn locals(&mut self) -> impl Iterator<Item = &mut LocalID> {
        let Self { position, varyings, fragment_position, front_facing, colors, depth } = self;
        let places = position.iter_mut().chain(fragment_position).chain(colors).flatten();
        places.chain(varyings.iter_mut().map(|(id, _)| id)).chain(front_facing).chain(depth)
    }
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

    /// Whether the body assigns a value, by value index. (The optimizer leaves no numbers
    /// without a value.)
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
        self.shared_size_with(&Scalar::size)
    }

    /// The same where elements take as many bytes as `size` says.
    pub fn shared_size_with(&self, size: &dyn Fn(Scalar) -> u32) -> u64 {
        self.shared.iter().map(|s| (s.length as u64 * size(s.scalar) as u64).next_multiple_of(16)).sum()
    }

    /// Bytes of the private arrays of an invocation.
    pub fn private_size(&self) -> u64 {
        self.locals.iter().filter_map(|l| Some(l.length? as u64 * l.scalar.size().max(4) as u64)).sum()
    }
}
