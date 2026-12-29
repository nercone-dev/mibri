//! Shared arrays, and private variables and arrays.

use super::{CraneliftWriter, Data, LocalSlot};
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, Value};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Where a shared array starts, and the type of its elements.
    pub(super) fn shared_array(&mut self, id: SharedID) -> (Scalar, Value) {
        let offset = self.shared[id.0 as usize];
        (self.kernel.shared[id.0 as usize].scalar, self.b.ins().iadd_imm_s(self.frame.shared, offset as i64))
    }

    /// The place for each lane, given the row of their indices.
    pub(super) fn places(&mut self, start: Value, index: &[Value], stride: u32) -> Vec<Value> {
        let places = (0..self.lanes).map(|lane| {
            let index = self.lane(Scalar::U32, index, lane);
            self.place(start, index, stride)
        });
        places.collect()
    }

    /// The place of each lane's element in a shared array, or the sink for lanes that are not active.
    pub(super) fn shared_places(&mut self, start: Value, scalar: Scalar, index: ValueID) -> Vec<Value> {
        let index = self.row(index);
        let places = self.places(start, &index, scalar.size());
        let mask = self.active.is_some().then(|| self.active_mask());
        let places =
            (0..).zip(places).map(|(lane, place)| self.place_or(mask.as_deref(), lane, place, self.frame.context));
        places.collect()
    }

    /// An index into an array without bound: that of lanes that are not active
    /// may be anything, and becomes zero.
    fn safe_index(&mut self, index: ValueID) -> Vec<Value> {
        let index = self.row(index);
        self.active_of(&index)
    }

    pub(super) fn load_shared(&mut self, id: SharedID, index: ValueID) -> Data {
        let (scalar, start) = self.shared_array(id);
        let each = |this: &mut Self| {
            let index = this.safe_index(index);
            let places = this.places(start, &index, scalar.size());
            this.load_lanes(scalar, &places)
        };
        match self.data(index) {
            Data::Uniform(index) => {
                let place = self.place(start, index, scalar.size());
                Data::Uniform(self.load_element(scalar, place))
            }
            Data::Linear(first, 1) => {
                let condition = self.all_active();
                let consecutive = |this: &mut Self| {
                    let place = this.place(start, first, scalar.size());
                    this.load_row(scalar, place)
                };
                Data::Varying(self.fast_or_slow(condition, consecutive, each))
            }
            _ => Data::Varying(each(self)),
        }
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (scalar, start) = self.shared_array(id);
        let at = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&at, self.uniform(value)) {
            let place = self.place(start, *index, scalar.size());
            return self.store_element(scalar, value, place);
        }
        let each = |this: &mut Self| {
            let places = this.shared_places(start, scalar, index);
            let row = this.row(value);
            this.store_lanes(scalar, &row, &places);
            Vec::new()
        };
        if let Data::Linear(first, 1) = at {
            let condition = self.all_active();
            let consecutive = |this: &mut Self| {
                let place = this.place(start, first, scalar.size());
                let row = this.row(value);
                this.store_row(scalar, &row, place);
                Vec::new()
            };
            self.fast_or_slow(condition, consecutive, each);
        } else {
            each(self);
        }
    }

    pub(super) fn load_local(&mut self, id: LocalID, index: Option<ValueID>) -> Data {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variables) => {
                let variables = variables.clone();
                let values = self.read(&variables);
                let is_row = self.divergence.is_local_varying(id);
                return if is_row { Data::Varying(values) } else { Data::Uniform(values[0]) };
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let start = self.b.ins().iadd_imm_s(self.frame.context, offset as i64);
        if let Some(index) = self.uniform(index) {
            let place = self.place(start, index, self.row_size(scalar));
            return Data::Varying(self.load_vectors(scalar, place));
        }
        let index = self.safe_index(index);
        let rows = self.places(start, &index, self.row_size(scalar));
        let (ty, size) = (Self::vector_type(scalar).lane_type(), Self::lane_size(scalar) as i32);
        let lanes = (0..).zip(rows).map(|(lane, row)| self.b.ins().load(ty, Self::flags(), row, lane * size));
        let lanes: Vec<_> = lanes.collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variables) => {
                let variables = variables.clone();
                let new = if !self.divergence.is_local_varying(id) {
                    vec![self.leading(value)]
                } else {
                    let new = self.row(value);
                    if self.active.is_some() && !whole {
                        let (active, old) = (self.active_mask(), self.read(&variables));
                        self.select(scalar, &active, &new, &old)
                    } else {
                        new
                    }
                };
                return self.assign(&variables, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let start = self.b.ins().iadd_imm_s(self.frame.context, offset as i64);
        let mut row = self.row(value);
        if let Some(index) = self.uniform(index) {
            let place = self.place(start, index, self.row_size(scalar));
            if self.active.is_some() {
                let old = self.load_vectors(scalar, place);
                let active = self.active_mask();
                row = self.select(scalar, &active, &row, &old);
            }
            return self.store_vectors(&row, place);
        }
        let index = self.row(index);
        let rows = self.places(start, &index, self.row_size(scalar));
        let mask = self.active.is_some().then(|| self.active_mask());
        for (lane, place) in (0..).zip(rows) {
            let place = self.b.ins().iadd_imm_s(place, (lane * Self::lane_size(scalar)) as i64);
            let place = self.place_or(mask.as_deref(), lane, place, self.frame.context);
            let value = self.lane(scalar, &row, lane);
            self.b.ins().store(Self::flags(), value, place, 0);
        }
    }
}
