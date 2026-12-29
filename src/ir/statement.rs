//! Statements: what a kernel does, one after the other.

use super::*;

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

    /// The values that this statement itself assigns.
    pub fn results(&self) -> &[ValueID] {
        match self {
            Self::Let(id, _) | Self::For { index: id, .. } => std::slice::from_ref(id),
            Self::Texture(ids, _) => ids,
            _ => &[],
        }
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

    /// The same, to change them.
    pub fn blocks_mut(&mut self) -> [Option<&mut Block>; 2] {
        match self {
            Self::If { then, otherwise, .. } => [Some(then), Some(otherwise)],
            Self::For { body, .. } => [Some(body), None],
            Self::While { head, body, .. } => [Some(head), Some(body)],
            _ => [None, None],
        }
    }

    /// Calls `f` on every statement of a block, each before those inside of it.
    pub fn walk<'a>(block: &'a [Self], f: &mut dyn FnMut(&'a Self)) {
        for statement in block {
            f(statement);
            statement.blocks().into_iter().flatten().for_each(|block| Self::walk(block, f));
        }
    }

    /// Whether the lanes of a subgroup do it together, which all of them have to reach.
    pub fn is_collective(&self) -> bool {
        match self {
            Self::Let(_, op) => op.is_collective(),
            Self::TileZero(_) | Self::TileLoad { .. } | Self::TileStore { .. } | Self::TileMultiply { .. } => true,
            _ => false,
        }
    }

    /// Whether `test` holds for this statement or any inside it.
    pub fn contains(&self, test: &dyn Fn(&Statement) -> bool) -> bool {
        test(self) || self.blocks().into_iter().flatten().any(|block| block.iter().any(|s| s.contains(test)))
    }
}
