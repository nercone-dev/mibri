//! Shared arrays, and private variables and arrays.

use super::memory::LanePlaces;
use super::variables::Variable;
use super::{Data, LocalSlot, RustWriter};
use crate::ir::*;

/// Where the lanes find their elements of a private array.
enum PrivatePlaces {
    /// The place of a row with one for each.
    Row(String),
    Lanes(LanePlaces),
}

impl<'a> RustWriter<'a> {
    /// Where a shared array starts, and the type of its elements.
    pub(super) fn shared_array(&self, id: SharedID) -> (Scalar, String) {
        (self.kernel.shared[id.0 as usize].scalar, format!("shared.add({})", self.shared[id.0 as usize]))
    }

    /// The place of each lane's element in a shared array, whose index is below its length
    /// in all active lanes.
    pub(super) fn shared_places(&self, id: SharedID, index: ValueID) -> LanePlaces {
        let (scalar, start) = self.shared_array(id);
        let (starts, index) = (self.same_places(&start), self.row(index));
        let places = format!("Memory::places({starts}, {index}, {})", scalar.size());
        LanePlaces { places, mask: self.active_mask() }
    }

    pub(super) fn load_shared(&self, id: SharedID, index: ValueID) -> Data {
        let ((scalar, start), lanes) = (self.shared_array(id), self.lanes);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let each = || {
            let LanePlaces { places, mask } = self.shared_places(id, index);
            format!("Memory::read_each::<{row_element}, {lanes}>({mask}, {places})")
        };
        let row = match self.data(index) {
            Data::Uniform(index) => {
                let value = format!("Memory::read::<{element}>(Memory::place({start}, {index}, {}))", scalar.size());
                return Data::Uniform(Self::loaded(scalar, false, value));
            }
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({start}, {first}, {})", scalar.size());
                let fast = format!("Memory::read_row::<{row_element}, {lanes}>({place})");
                Self::fast_or_slow([self.all_active(), None], &fast, &each())
            }
            _ => each(),
        };
        Data::Varying(Self::loaded_row(scalar, row))
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let ((scalar, start), lanes) = (self.shared_array(id), self.lanes);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let at = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&at, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            let place = format!("Memory::place({start}, {index}, {})", scalar.size());
            return self.code.line(format!("Memory::write::<{element}>({place}, {value});"));
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(row_element, &self.shared_places(id, index), &row);
        let text = match at {
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({start}, {first}, {})", scalar.size());
                let fast = format!("Memory::write_row::<{row_element}, {lanes}>({place}, {row})");
                Self::fast_or_slow([self.all_active(), None], &fast, &each)
            }
            _ => each,
        };
        self.code.line(text + ";");
    }

    /// The places in a private array that starts at this offset of the context.
    fn private_places(&self, scalar: Scalar, offset: u32, index: ValueID) -> PrivatePlaces {
        let (size, stride) = (Self::lane_size(scalar), self.row_size(scalar));
        if let Some(index) = self.uniform(index) {
            return PrivatePlaces::Row(format!("Memory::place(context.add({offset}), {index}, {stride})"));
        }
        let own = format!("Mask::<{}>::count(0, {size})", self.lanes);
        let starts = format!("{own}.map(|lane| context.add({offset} + lane as usize))");
        let places = format!("Memory::places({starts}, {}, {stride})", self.row(index));
        PrivatePlaces::Lanes(LanePlaces { places, mask: self.active_mask() })
    }

    pub(super) fn load_local(&self, id: LocalID, index: Option<ValueID>) -> Data {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(Variable { name, is_row, .. }) => {
                return if *is_row { Data::Varying(name.clone()) } else { Data::Uniform(name.clone()) };
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        // (Elements of private arrays are what lanes hold.)
        let (held, lanes) = (Self::lane_type(scalar), self.lanes);
        Data::Varying(match self.private_places(scalar, offset, index) {
            PrivatePlaces::Row(place) => format!("Memory::read_row::<{held}, {lanes}>({place})"),
            PrivatePlaces::Lanes(LanePlaces { places, mask }) => {
                format!("Memory::read_each::<{held}, {lanes}>({mask}, {places})")
            }
        })
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variable) => {
                let variable = variable.clone();
                let new = self.operand(variable.is_row, value);
                let new = match &self.active {
                    Some(active) if variable.is_row && !whole => {
                        format!("V::select({}, {new}, {})", active.name, variable.name)
                    }
                    _ => new,
                };
                return self.assign(&variable, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let (held, lanes, row) = (Self::lane_type(scalar), self.lanes, self.row(value));
        let text = match self.private_places(scalar, offset, index) {
            PrivatePlaces::Row(place) => {
                let new = match &self.active {
                    Some(active) => {
                        let old = format!("Memory::read_row::<{held}, {lanes}>({place})");
                        format!("V::select({}, {row}, {old})", active.name)
                    }
                    None => row,
                };
                format!("Memory::write_row::<{held}, {lanes}>({place}, {new})")
            }
            PrivatePlaces::Lanes(places) => self.write_each(held, &places, &row),
        };
        self.code.line(text + ";");
    }
}
