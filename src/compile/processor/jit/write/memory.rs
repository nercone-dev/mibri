//! Buffers, and where the lanes reach them.

use super::{CraneliftWriter, Data};
use crate::compile::processor::machine::Zeros;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};

/// How the lanes reach their elements. `inside` is whether the element, or all of the row, is
/// inside of the bound: nothing if there is none to ask for.
pub(super) enum Pattern {
    /// All have the same.
    Same { place: Value, inside: Option<Value> },
    /// They are neighbours, from this place on.
    Consecutive { place: Value, inside: Option<Value> },
    /// There are so many bytes from one to the next.
    Strided { place: Value, bytes: i64, inside: Value },
    /// Each may be anywhere.
    Scattered,
}

/// The place that the index counts from.
enum Start {
    Same(Value),
    /// The roots and bases that it is made of in each lane.
    Varying(Vec<Value>, Option<Vec<Value>>),
}

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Steps of an index from lane to lane that are taken for such, and not for small numbers
    /// below zero.
    const MOST_STEP: u32 = 1 << 20;

    /// Where the buffer starts that a parameter is.
    pub(super) fn buffer(&self, parameter: u32) -> Value {
        match self.frame.buffers[parameter as usize] {
            Some(start) => start,
            None => unreachable!("the parameter is a buffer"),
        }
    }

    pub(super) fn root(&mut self, address: &Address) -> Data {
        match address.root {
            Root::Pointer(pointer) => self.data(pointer),
            Root::Parameter(index) => Data::Uniform(self.buffer(index)),
        }
    }

    /// The place that the index counts from, given its parts in one lane.
    pub(super) fn displaced(&mut self, address: &Address, root: Value, base: Option<Value>) -> Value {
        let mut start = root;
        if let Some(base) = base {
            let bytes = self.b.ins().imul_imm_s(base, address.stride as i64);
            start = self.b.ins().iadd(start, bytes);
        }
        if address.offset == 0 { start } else { self.b.ins().iadd_imm_s(start, address.offset as i64) }
    }

    pub(super) fn place(&mut self, start: Value, index: Value, stride: u32) -> Value {
        let index = self.b.ins().uextend(types::I64, index);
        let bytes = self.b.ins().imul_imm_s(index, stride as i64);
        self.b.ins().iadd(start, bytes)
    }

    /// The place for each lane, so many bytes from one to the next.
    pub(super) fn strided_places(&mut self, place: Value, bytes: i64) -> Vec<Value> {
        (0..self.lanes as i64).map(|lane| self.b.ins().iadd_imm_s(place, lane * bytes)).collect()
    }

    /// The place of a lane, or the other one if the lane is not in the mask.
    pub(super) fn place_or(&mut self, mask: Option<&[Value]>, lane: u32, place: Value, other: Value) -> Value {
        let Some(mask) = mask else { return place };
        let is_there = self.lane(Scalar::Bool, mask, lane);
        self.b.ins().select(is_there, place, other)
    }

    /// Finds out how the lanes reach a buffer, whose elements have `size` bytes.
    pub(super) fn pattern(&mut self, address: &Address, size: u32) -> Pattern {
        let root = self.root(address);
        let base = address.base.map(|base| self.data(base));
        let index = self.data(address.index);
        let bound = address.bound.map(|bound| self.data(bound));
        let common = |data: &Option<Data>| match data {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(*value)),
            _ => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) = (root, common(&base), common(&bound)) else {
            return Pattern::Scattered;
        };
        match index {
            Data::Uniform(index) => {
                let inside = bound.map(|bound| self.b.ins().icmp(IntCC::UnsignedLessThan, index, bound));
                Pattern::Same { place: self.element(address, root, base, index), inside }
            }
            Data::Linear(first, 1) if address.stride == size => {
                let inside = bound.map(|bound| {
                    let last = self.last_index(first, 1);
                    let bound = self.b.ins().uextend(types::I64, bound);
                    self.b.ins().icmp(IntCC::UnsignedLessThan, last, bound)
                });
                Pattern::Consecutive { place: self.element(address, root, base, first), inside }
            }
            // (If the last lane is inside, and its index did not wrap, all are.)
            Data::Linear(first, step) if step <= Self::MOST_STEP => {
                let bound = match bound {
                    Some(bound) => self.b.ins().uextend(types::I64, bound),
                    None => self.b.ins().iconst(types::I64, 1 << 32),
                };
                let last = self.last_index(first, step);
                let inside = self.b.ins().icmp(IntCC::UnsignedLessThan, last, bound);
                let bytes = step as i64 * address.stride as i64;
                Pattern::Strided { place: self.element(address, root, base, first), bytes, inside }
            }
            _ => Pattern::Scattered,
        }
    }

    /// The place of an element, given the parts of its address in one lane.
    pub(super) fn element(&mut self, address: &Address, root: Value, base: Option<Value>, index: Value) -> Value {
        let start = self.displaced(address, root, base);
        self.place(start, index, address.stride)
    }

    /// The index of the last lane with 64 bits, so that it cannot wrap.
    fn last_index(&mut self, first: Value, step: u32) -> Value {
        let first = self.b.ins().uextend(types::I64, first);
        self.b.ins().iadd_imm_s(first, (self.lanes as i64 - 1) * step as i64)
    }

    /// The place for each lane, or `other` for lanes that are not active or outside.
    pub(super) fn lane_places(&mut self, address: &Address, other: Value) -> Vec<Value> {
        let start = self.start(address);
        let same_index = self.uniform(address.index);
        let index = self.row(address.index);
        let mut mask = self.active.is_some().then(|| self.active_mask());
        if let Some(bound) = address.bound {
            let bound = self.row(bound);
            let inside = self.compare_rows(Scalar::U32, CompareOp::Lt, &index, &bound);
            mask = Some(match mask {
                Some(mask) => self.both(&mask, &inside),
                None => inside,
            });
        }
        let places = (0..self.lanes).map(|lane| {
            let start = match &start {
                Start::Same(start) => *start,
                Start::Varying(roots, bases) => {
                    let root = self.lane(Scalar::U64, roots, lane);
                    let base = bases.as_ref().map(|bases| self.lane(Scalar::U64, bases, lane));
                    self.displaced(address, root, base)
                }
            };
            let index = match same_index {
                Some(index) => index,
                None => self.lane(Scalar::U32, &index, lane),
            };
            let place = self.place(start, index, address.stride);
            self.place_or(mask.as_deref(), lane, place, other)
        });
        places.collect()
    }

    /// What is the same in all lanes is computed once.
    fn start(&mut self, address: &Address) -> Start {
        match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => Start::Same(self.displaced(address, root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => Start::Same(self.displaced(address, root, Some(base))),
            _ => {
                let roots = match address.root {
                    Root::Pointer(pointer) => self.row(pointer),
                    Root::Parameter(index) => self.splat(Scalar::U64, self.buffer(index)),
                };
                Start::Varying(roots, address.base.map(|base| self.row(base)))
            }
        }
    }

    pub(super) fn load(&mut self, address: &Address, scalar: Scalar) -> Data {
        let each = |this: &mut Self| {
            let nothing = this.b.ins().iconst(types::I64, Zeros::address() as i64);
            let places = this.lane_places(address, nothing);
            this.load_lanes(scalar, &places)
        };
        Data::Varying(match self.pattern(address, scalar.size()) {
            Pattern::Same { mut place, inside } => {
                if let Some(inside) = inside {
                    let nothing = self.b.ins().iconst(types::I64, Zeros::address() as i64);
                    place = self.b.ins().select(inside, place, nothing);
                }
                return Data::Uniform(self.load_element(scalar, place));
            }
            Pattern::Consecutive { place, inside } => {
                // Without a bound only the active lanes are known to be inside.
                let condition = if inside.is_some() { inside } else { self.all_active() };
                self.fast_or_slow(condition, |this| this.load_row(scalar, place), each)
            }
            Pattern::Strided { place, bytes, inside } => {
                let active = if address.bound.is_none() { self.all_active() } else { None };
                let condition = self.both_conditions(Some(inside), active);
                let strided = |this: &mut Self| {
                    let places = this.strided_places(place, bytes);
                    this.load_lanes(scalar, &places)
                };
                self.fast_or_slow(condition, strided, each)
            }
            Pattern::Scattered => each(self),
        })
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        let pattern = self.pattern(address, scalar.size());
        let same = self.uniform(value);
        let each = |this: &mut Self| {
            let places = this.lane_places(address, this.frame.context);
            let row = this.row(value);
            this.store_lanes(scalar, &row, &places);
            Vec::new()
        };
        match (pattern, same) {
            (Pattern::Same { mut place, inside }, Some(value)) => {
                if let Some(inside) = inside {
                    place = self.b.ins().select(inside, place, self.frame.context);
                }
                self.store_element(scalar, value, place);
            }
            (Pattern::Consecutive { place, inside }, _) => {
                let active = self.all_active();
                let condition = self.both_conditions(inside, active);
                let consecutive = |this: &mut Self| {
                    let row = this.row(value);
                    this.store_row(scalar, &row, place);
                    Vec::new()
                };
                self.fast_or_slow(condition, consecutive, each);
            }
            (Pattern::Strided { place, bytes, inside }, _) => {
                let active = self.all_active();
                let condition = self.both_conditions(Some(inside), active);
                let strided = |this: &mut Self| {
                    let row = this.row(value);
                    let places = this.strided_places(place, bytes);
                    this.store_lanes(scalar, &row, &places);
                    Vec::new()
                };
                self.fast_or_slow(condition, strided, each);
            }
            _ => {
                each(self);
            }
        }
    }

    fn both_conditions(&mut self, a: Option<Value>, b: Option<Value>) -> Option<Value> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.b.ins().band(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// Does the usual thing if `condition` holds, and otherwise the slow one. Both give as many
    /// values.
    pub(super) fn fast_or_slow(
        &mut self,
        condition: Option<Value>,
        fast: impl FnOnce(&mut Self) -> Vec<Value>,
        slow: impl FnOnce(&mut Self) -> Vec<Value>,
    ) -> Vec<Value> {
        let Some(condition) = condition else { return fast(self) };
        let [quick, careful, merge] = std::array::from_fn(|_| self.b.create_block());
        self.b.set_cold_block(careful);
        self.b.ins().brif(condition, quick, &[], careful, &[]);
        self.b.seal_block(quick);
        self.b.seal_block(careful);
        self.b.switch_to_block(quick);
        let values = fast(self);
        let results = values.iter().map(|value| {
            let ty = self.b.func.dfg.value_type(*value);
            self.b.append_block_param(merge, ty)
        });
        let results = results.collect();
        let arguments: Vec<_> = values.into_iter().map(Into::into).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.switch_to_block(careful);
        let arguments: Vec<_> = slow(self).into_iter().map(Into::into).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.seal_block(merge);
        self.b.switch_to_block(merge);
        results
    }
}
