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

    /// Changes a kernel, or tells with `false` that it has to stay as it is. It has to be started
    /// with [`groups`](Self::groups) then, and never with a number of workgroups that the device
    /// reads from memory. `is_divided` says whether a dispatch may come in parts, whose first
    /// workgroup is in the arguments.
    pub fn run(kernel: &'a mut Kernel, is_divided: bool) -> bool {
        let Some(few) = Self::few(kernel.workgroup).filter(|_| kernel.is_independent()) else { return false };
        let size = kernel.workgroup;
        let mut gatherer = Self { kernel, start: Block::new(), places: Vec::new() };
        let number = gatherer.invocation(is_divided);
        let counts = gatherer.group_counts(size);
        let (all, zero) = gatherer.find_places(number, counts, size, few);
        // The last workgroup may have more invocations than there are.
        let condition = gatherer.emit(Scalar::Bool, Op::Compare(CompareOp::Lt, number, all));

        let Self { kernel, start: mut body, places } = gatherer;
        let mut then = std::mem::take(&mut kernel.body);
        Self::replace(&mut then, &places, zero);
        body.push(Statement::If { condition, then, otherwise: Block::new() });
        kernel.body = body;
        kernel.workgroup = [Self::SIZE, 1, 1];
        Optimizer::run(kernel);
        debug_assert_eq!(Validator::check(kernel), Ok(()));
        true
    }

    /// The number of the invocation among all of the dispatch.
    fn invocation(&mut self, is_divided: bool) -> ValueID {
        let mut group = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupID(0)));
        if is_divided {
            let first = self.emit(Scalar::U32, Op::Argument(Kernel::first_group(0)));
            group = self.binary(BinaryOp::Add, first, group);
        }
        let first = self.with(BinaryOp::Mul, group, Self::SIZE);
        let local = self.emit(Scalar::U32, Op::Builtin(Builtin::LocalID(0)));
        self.binary(BinaryOp::Add, first, local)
    }

    /// The workgroups that there would have been along each axis.
    fn group_counts(&mut self, size: [u32; 3]) -> [ValueID; 3] {
        [0, 1, 2].map(|axis: u8| {
            let asked = self.emit(Scalar::U32, Op::Argument(Kernel::dispatch_size(axis)));
            // (Rounded up without a sum that could wrap.)
            let last = self.with(BinaryOp::Sub, asked, 1);
            let last = self.with(BinaryOp::Div, last, size[axis as usize]);
            self.with(BinaryOp::Add, last, 1)
        })
    }

    /// Computes where the invocation would have been, and notes it in `places`. Gives the number
    /// of all invocations, and a zero.
    fn find_places(&mut self, number: ValueID, counts: [ValueID; 3], size: [u32; 3], few: u32) -> (ValueID, ValueID) {
        let group = self.with(BinaryOp::Div, number, few);
        let own = self.with(BinaryOp::Rem, number, few);
        let in_plane = self.binary(BinaryOp::Mul, counts[0], counts[1]);
        let zero = self.number(0);
        let groups = self.group_places(group, counts, in_plane, zero);
        let mut before = 1;
        for axis in 0..3u8 {
            let index = axis as usize;
            let group = self.emit(Scalar::U32, Op::LoadLocal { id: groups[index], index: None });
            let place = self.with(BinaryOp::Div, own, before);
            let place = self.with(BinaryOp::Rem, place, size[index]);
            before *= size[index];
            self.places.extend([
                (Op::Builtin(Builtin::GroupID(axis)), group),
                (Op::Builtin(Builtin::GroupCount(axis)), counts[index]),
                (Op::Builtin(Builtin::LocalID(axis)), place),
                // (Where a part of the dispatch starts is a part of `group`.)
                (Op::Argument(Kernel::first_group(axis)), zero),
            ]);
        }
        let all = self.binary(BinaryOp::Mul, in_plane, counts[2]);
        (self.with(BinaryOp::Mul, all, few), zero)
    }

    /// Variables with the place of a workgroup along each axis, from its number.
    fn group_places(&mut self, group: ValueID, counts: [ValueID; 3], in_plane: ValueID, zero: ValueID) -> [LocalID; 3] {
        // Most dispatches are a single row, which needs none of the divisions.
        let others = self.binary(BinaryOp::Mul, counts[1], counts[2]);
        let one = self.number(1);
        let is_row = self.emit(Scalar::Bool, Op::Compare(CompareOp::Eq, others, one));
        let places = [(); 3].map(|()| {
            self.kernel.locals.push(Local { scalar: Scalar::U32, length: None });
            LocalID(self.kernel.locals.len() as u32 - 1)
        });
        let store = |values: [ValueID; 3]| -> Block {
            places.into_iter().zip(values).map(|(id, value)| Statement::StoreLocal { id, index: None, value }).collect()
        };
        let before = std::mem::take(&mut self.start);
        let y = self.binary(BinaryOp::Div, group, counts[0]);
        let y = self.binary(BinaryOp::Rem, y, counts[1]);
        let x = self.binary(BinaryOp::Rem, group, counts[0]);
        let z = self.binary(BinaryOp::Div, group, in_plane);
        let mut otherwise = std::mem::replace(&mut self.start, before);
        otherwise.extend(store([x, y, z]));
        self.start.push(Statement::If { condition: is_row, then: store([group, zero, zero]), otherwise });
        places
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

    /// Puts the values from `places` where the body asks for its place.
    fn replace(block: &mut Block, places: &[(Op, ValueID)], zero: ValueID) {
        for statement in block {
            if let Statement::Let(_, op) = statement
                && let Some((_, value)) = places.iter().find(|(known, _)| known == op)
            {
                *op = Op::Binary(BinaryOp::Add, *value, zero);
            }
            statement.blocks_mut().into_iter().flatten().for_each(|block| Self::replace(block, places, zero));
        }
    }
}
