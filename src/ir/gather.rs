//! Puts small workgroups together, for GPUs.

use super::*;

/// Puts small workgroups together whose invocations need nothing of each other.
///
/// A GPU gives a workgroup at least one subgroup of its own. With a single invocation in each,
/// one lane works and all others wait, so that a kernel takes 32 times as long, or 64. Here
/// invocations are counted through instead, one after the other, and each finds out from its
/// number which workgroup it would have been in.
pub struct Gatherer<'a> {
    kernel: &'a mut Kernel,
    /// What is computed before the body.
    start: Block,
    /// What each builtin value became.
    places: Vec<(Op, ValueID)>,
}

impl<'a> Gatherer<'a> {
    /// Invocations of the workgroups that are made.
    pub const SIZE: u32 = 64;
    /// Workgroups with as many invocations fill a subgroup of most devices.
    const FULL: u32 = 32;

    /// Invocations that a workgroup of this size has, if they are too few for a subgroup.
    pub fn few(workgroup: [u32; 3]) -> Option<u32> {
        let size = workgroup.iter().fold(1u32, |product, n| product.saturating_mul(*n));
        (1..Self::FULL).contains(&size).then_some(size)
    }

    /// Whether no invocation can tell which others are in its workgroup or subgroup.
    fn is_possible(kernel: &Kernel) -> bool {
        let is_together = |s: &Statement| {
            matches!(
                s,
                Statement::Barrier
                    | Statement::StoreShared { .. }
                    | Statement::TileZero(_)
                    | Statement::TileLoad { .. }
                    | Statement::TileStore { .. }
                    | Statement::TileMultiply { .. }
                    | Statement::Let(
                        _,
                        Op::Subgroup(..)
                            | Op::Shuffle(..)
                            | Op::Any(_)
                            | Op::All(_)
                            | Op::LoadShared { .. }
                            | Op::Builtin(
                                Builtin::Lane
                                    | Builtin::SubgroupID
                                    | Builtin::SubgroupSize
                                    | Builtin::SubgroupCount
                                    | Builtin::GroupsInRow
                            )
                    )
            )
        };
        kernel.stage == Stage::Compute
            && !kernel.collective
            && kernel.shared.is_empty()
            && kernel.tiles.is_empty()
            && !kernel.contains(&is_together)
    }

    /// Changes a kernel, or tells with `false` that it has to stay as it is. It has to be started
    /// with [`groups`](Self::groups) then, and never with a number of workgroups that the device
    /// reads from memory. `is_divided` says whether a dispatch may come in parts, whose first
    /// workgroup is in the arguments.
    pub fn run(kernel: &'a mut Kernel, is_divided: bool) -> bool {
        let Some(few) = Self::few(kernel.workgroup).filter(|_| Self::is_possible(kernel)) else { return false };
        let size = kernel.workgroup;
        let mut gatherer = Self { kernel, start: Block::new(), places: Vec::new() };
        let g = &mut gatherer;
        let mut group = g.emit(Scalar::U32, Op::Builtin(Builtin::GroupID(0)));
        if is_divided {
            let first = g.emit(Scalar::U32, Op::Argument(16));
            group = g.binary(BinaryOp::Add, first, group);
        }
        let first = g.with(BinaryOp::Mul, group, Self::SIZE);
        let local = g.emit(Scalar::U32, Op::Builtin(Builtin::LocalID(0)));
        let number = g.binary(BinaryOp::Add, first, local);

        // The workgroups that there would have been, and the one of this invocation.
        let counts: [ValueID; 3] = std::array::from_fn(|axis| {
            let asked = g.emit(Scalar::U32, Op::Argument(axis as u32 * 4));
            // (Rounded up without a sum that could wrap.)
            let last = g.with(BinaryOp::Sub, asked, 1);
            let last = g.with(BinaryOp::Div, last, size[axis]);
            g.with(BinaryOp::Add, last, 1)
        });
        let (group, own) = (g.with(BinaryOp::Div, number, few), g.with(BinaryOp::Rem, number, few));
        let in_plane = g.binary(BinaryOp::Mul, counts[0], counts[1]);
        let zero = g.number(0);
        // Most dispatches are a single row, which needs none of the divisions.
        let others = g.binary(BinaryOp::Mul, counts[1], counts[2]);
        let one = g.number(1);
        let is_row = g.emit(Scalar::Bool, Op::Compare(CompareOp::Eq, others, one));
        let places: [LocalID; 3] = std::array::from_fn(|_| {
            g.kernel.locals.push(Local { scalar: Scalar::U32, length: None });
            LocalID(g.kernel.locals.len() as u32 - 1)
        });
        let store = |id: LocalID, value: ValueID| Statement::StoreLocal { id, index: None, value };
        let outside = std::mem::take(&mut g.start);
        let y = g.binary(BinaryOp::Div, group, counts[0]);
        let y = g.binary(BinaryOp::Rem, y, counts[1]);
        let x = g.binary(BinaryOp::Rem, group, counts[0]);
        let z = g.binary(BinaryOp::Div, group, in_plane);
        g.start.extend([store(places[0], x), store(places[1], y), store(places[2], z)]);
        let otherwise = std::mem::replace(&mut g.start, outside);
        let then = vec![store(places[0], group), store(places[1], zero), store(places[2], zero)];
        g.start.push(Statement::If { condition: is_row, then, otherwise });

        let mut before = 1;
        for axis in 0..3u8 {
            let index = axis as usize;
            let group = g.emit(Scalar::U32, Op::LoadLocal { id: places[index], index: None });
            let place = g.with(BinaryOp::Div, own, before);
            let place = g.with(BinaryOp::Rem, place, size[index]);
            before *= size[index];
            g.places.extend([
                (Op::Builtin(Builtin::GroupID(axis)), group),
                (Op::Builtin(Builtin::GroupCount(axis)), counts[index]),
                (Op::Builtin(Builtin::LocalID(axis)), place),
                // (Where a part of the dispatch starts is a part of `group`.)
                (Op::Argument(16 + axis as u32 * 4), zero),
            ]);
        }
        // The last workgroup may have more invocations than there are.
        let all = g.binary(BinaryOp::Mul, in_plane, counts[2]);
        let all = g.with(BinaryOp::Mul, all, few);
        let condition = g.emit(Scalar::Bool, Op::Compare(CompareOp::Lt, number, all));
        let mut then = std::mem::take(&mut g.kernel.body);
        g.replace(&mut then, zero);
        let mut body = std::mem::take(&mut g.start);
        body.push(Statement::If { condition, then, otherwise: Block::new() });
        let Self { kernel, .. } = gatherer;
        kernel.body = body;
        kernel.workgroup = [Self::SIZE, 1, 1];
        Optimizer::run(kernel);
        debug_assert_eq!(Validator::check(kernel), Ok(()));
        true
    }

    /// The workgroups to start in place of these, of `few` invocations each. `None` if there are
    /// too many to be counted.
    pub fn groups(groups: [u32; 3], few: u32) -> Option<[u32; 3]> {
        let all = groups.iter().try_fold(few, |product, n| product.checked_mul(*n))?;
        // (Those of the last workgroup are counted, too.)
        all.checked_add(Self::SIZE)?;
        Some([all.div_ceil(Self::SIZE), 1, 1])
    }

    fn emit(&mut self, scalar: Scalar, op: Op) -> ValueID {
        self.kernel.values.push(scalar);
        let id = ValueID(self.kernel.values.len() as u32 - 1);
        self.start.push(Statement::Let(id, op));
        id
    }

    fn number(&mut self, value: u32) -> ValueID {
        self.emit(Scalar::U32, Op::Constant(Constant::u32(value)))
    }

    fn binary(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        self.emit(Scalar::U32, Op::Binary(op, a, b))
    }

    fn with(&mut self, op: BinaryOp, a: ValueID, by: u32) -> ValueID {
        match op {
            BinaryOp::Mul | BinaryOp::Div if by == 1 => a,
            BinaryOp::Rem if by == 1 => self.number(0),
            _ => {
                let by = self.number(by);
                self.binary(op, a, by)
            }
        }
    }

    fn replace(&self, block: &mut Block, zero: ValueID) {
        for statement in block {
            match statement {
                Statement::Let(_, op) => {
                    if let Some((_, value)) = self.places.iter().find(|(known, _)| known == op) {
                        *op = Op::Binary(BinaryOp::Add, *value, zero);
                    }
                }
                Statement::If { then, otherwise, .. } => {
                    self.replace(then, zero);
                    self.replace(otherwise, zero);
                }
                Statement::For { body, .. } => self.replace(body, zero),
                Statement::While { head, body, .. } => {
                    self.replace(head, zero);
                    self.replace(body, zero);
                }
                _ => {}
            }
        }
    }
}
