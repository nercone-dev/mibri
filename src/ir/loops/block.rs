//! Blocks without loops through memory, asked once whether all of their indices are inside.

use super::{Divider, Index, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Indices with the same bound that are the same number and a constant.
struct Group {
    /// What they have in common.
    base: ValueID,
    bound: ValueID,
    least: i64,
    most: i64,
}

/// What a block computes from nothing but numbers that are there before it, and its indices that are
/// made of these.
struct Beginning {
    values: HashSet<ValueID>,
    groups: Vec<Group>,
    indices: HashSet<Index>,
    /// Loads and stores with these indices.
    accesses: usize,
}

impl Beginning {
    fn of(values: &Values, block: &Block) -> Self {
        let mut inside = HashSet::new();
        Divider::assigned(block, &mut inside);
        let mut this = Self { values: HashSet::new(), groups: Vec::new(), indices: HashSet::new(), accesses: 0 };
        for statement in block {
            let mut is_known = true;
            let is_told = |this: &Self, id: ValueID| !inside.contains(&id) || this.values.contains(&id);
            match statement {
                Statement::Let(id, op) if op.is_pure() => {
                    let mut operands = *op;
                    operands.operands(&mut |id| is_known &= is_told(&this, *id));
                    if is_known {
                        this.values.insert(*id);
                    }
                }
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => {
                    let index = Index::of(address);
                    if let Some(bound) = index.bound
                        && is_told(&this, bound)
                        && is_told(&this, index.value)
                    {
                        this.accesses += 1;
                        if this.indices.insert(index) {
                            this.add(values, index.value, bound);
                        }
                    }
                }
                _ => {}
            }
        }
        this
    }

    fn add(&mut self, values: &Values, index: ValueID, bound: ValueID) {
        let (base, constant) = values.split(index, &|_| false);
        for group in &mut self.groups {
            let (least, most) = (group.least.min(constant), group.most.max(constant));
            // (Numbers further apart could be on both sides of where they wrap.)
            if (group.base, group.bound) == (base, bound) && most - least < 1 << 31 {
                (group.least, group.most) = (least, most);
                return;
            }
        }
        self.groups.push(Group { base, bound, least: constant, most: constant });
    }
}

impl Divider {
    /// Accesses of a block from which on it pays to ask before all of them.
    const SEVERAL: usize = 3;

    /// Writes blocks without loops through memory a second time for the case that all indices which can be told at
    /// the start are inside of their buffers. A GPU then starts many loads together, and its compiler
    /// makes one of several that are neighbours.
    pub(super) fn open_blocks(&mut self, block: &mut Block) {
        // (Loops that read memory were written several times already.)
        let is_access = |s: &Statement| matches!(s, Statement::Let(_, Op::Load(_)) | Statement::Store { .. });
        let is_loop =
            |s: &Statement| matches!(s, Statement::For { .. } | Statement::While { .. }) && s.contains(&is_access);
        if !block.iter().any(|s| s.contains(&is_loop)) && self.open_block(block) {
            return;
        }
        for statement in block {
            if let Statement::If { then, otherwise, .. } = statement {
                self.open_blocks(then);
                self.open_blocks(otherwise);
            }
        }
    }

    /// `false` if there is nothing to gain.
    fn open_block(&mut self, block: &mut Block) -> bool {
        let beginning = Beginning::of(&self.values, block);
        let size = Self::size(block);
        if beginning.accesses < Self::SEVERAL || size > self.room {
            return false;
        }
        self.room -= size;
        let is_first = |statement: &Statement| match statement {
            Statement::Let(id, _) => beginning.values.contains(id),
            _ => false,
        };
        let (mut out, rest): (Block, Block) = std::mem::take(block).into_iter().partition(is_first);
        let mut are_inside = self.values.bool(&mut out, true);
        for group in &beginning.groups {
            let is_inside = self.is_group_inside(group, &mut out);
            are_inside = self.values.binary(&mut out, BinaryOp::And, are_inside, is_inside);
        }
        let mut then = Block::new();
        let mut names = HashMap::new();
        let mut unchecked = rest.clone();
        for statement in &mut unchecked {
            if let Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } = statement
                && beginning.indices.contains(&Index::of(address))
            {
                address.bound = None;
            }
        }
        self.values.copy(&unchecked, &mut names, None, &mut then);
        out.push(Statement::If { condition: are_inside, then, otherwise: rest });
        *block = out;
        true
    }

    /// Whether all indices of a group are below their bound. Numbers of 32 bits that wrap are enough for
    /// that: the first index is compared with the bound less the distance to the last one.
    fn is_group_inside(&mut self, group: &Group, out: &mut Block) -> ValueID {
        let v = &mut self.values;
        let first = v.with(out, BinaryOp::Add, group.base, group.least);
        let distance = group.most - group.least;
        let mut end = group.bound;
        if distance > 0 {
            let enough = v.with(out, BinaryOp::Max, end, distance);
            end = v.with(out, BinaryOp::Sub, enough, distance);
        }
        v.compare(out, CompareOp::Lt, first, end)
    }
}
