//! Buffers, shared memory, local variables and atomic operations.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    /// A pointer to an element of a buffer.
    fn buffer_element(&self, address: &Address, scalar: Scalar) -> String {
        self.buffer_element_at(address, self.value(address.index), scalar)
    }

    /// A pointer to the element `index` in place of the address's own.
    fn buffer_element_at(&self, address: &Address, index: String, scalar: Scalar) -> String {
        let (space, name, wide) = (self.dialect.buffer_space(), self.type_name(scalar), self.type_name(Scalar::U64));
        let root = match address.root {
            Root::Parameter(index) => format!("p{index}"),
            Root::Pointer(pointer) => format!("({space}uchar*){}", self.value(pointer)),
        };
        // The start of a part is added first: it is mostly the same in all lanes,
        // and the hardware can add an index of 32 bits by itself.
        let root = match address.base {
            Some(base) => format!("(({space}uchar*)({root}) + {} * {})", self.value(base), address.stride),
            None => root,
        };
        let Address { stride, offset, .. } = *address;
        let size = scalar.size();
        if stride == size && offset == 0 {
            format!("(({space}{name}*)({root}) + {index})")
        } else if stride.is_multiple_of(size) && offset.is_multiple_of(size) {
            let (stride, offset) = (stride / size, offset / size);
            format!("(({space}{name}*)({root}) + (({wide}){index} * {stride} + {offset}))")
        } else {
            format!("({space}{name}*)(({root}) + (({wide}){index} * {stride} + {offset}))")
        }
    }

    /// A pointer to an element of memory that invocations share.
    pub(super) fn element(&self, place: &MemoryPlace, scalar: Scalar) -> String {
        match place {
            MemoryPlace::Buffer(address) => self.buffer_element(address, scalar),
            MemoryPlace::Shared { id, index } => format!("(s{} + {})", id.0, self.value(*index)),
        }
    }

    /// The condition for the element to exist, if that is to be asked.
    fn inside(&self, address: &Address) -> Option<String> {
        address.bound.map(|bound| format!("{} < {}", self.value(address.index), self.value(bound)))
    }

    pub(super) fn load(&mut self, id: ValueID, address: &Address) {
        let scalar = self.kernel.scalar(id);
        let (id, name) = (id.0, self.type_name(scalar));
        let Some(inside) = self.inside(address) else {
            let pointer = self.buffer_element(address, scalar);
            self.line(format!("const {name} v{id} = *{pointer};"));
            return;
        };
        // Without a branch, so that loads need not wait for each
        // other: outside, element 0 is read and not used.
        let index = self.value(address.index);
        self.line(format!("const bool i{id} = {inside};"));
        let pointer = self.buffer_element_at(address, format!("(i{id} ? {index} : 0u)"), scalar);
        self.line(format!("const {name} x{id} = *{pointer};"));
        self.line(format!("const {name} v{id} = i{id} ? x{id} : ({name})0;"));
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let pointer = self.buffer_element(address, self.kernel.scalar(value));
        let store = format!("*{pointer} = {};", self.value(value));
        match self.inside(address) {
            Some(inside) => self.line(format!("if ({inside}) {store}")),
            None => self.line(store),
        }
    }

    pub(super) fn load_local(&self, id: LocalID, index: Option<ValueID>) -> String {
        match index {
            Some(index) => format!("l{}[{}]", id.0, self.value(index)),
            None => format!("l{}", id.0),
        }
    }

    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID) {
        self.line(format!("{} = {};", self.load_local(id, index), self.value(value)));
    }

    pub(super) fn load_shared(&self, scalar: Scalar, id: SharedID, index: ValueID) -> String {
        let is_set = if scalar == Scalar::Bool { " != 0" } else { "" };
        format!("s{}[{}]{is_set}", id.0, self.value(index))
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        self.line(format!("s{}[{}] = {};", id.0, self.value(index), self.value(value)));
    }

    pub(super) fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) {
        let operation = self.dialect.atomic(op, &self.atomic_element(id, place), &self.value(value));
        self.assign_inside(id, place, &operation);
    }

    pub(super) fn compare_exchange(&mut self, id: ValueID, place: &MemoryPlace, expected: ValueID, value: ValueID) {
        let (pointer, expected, value) = (self.atomic_element(id, place), self.value(expected), self.value(value));
        self.assign_inside(id, place, &format!("mibri_compare_exchange({pointer}, {expected}, {value})"));
    }

    fn atomic_element(&self, id: ValueID, place: &MemoryPlace) -> String {
        let scalar = self.kernel.scalar(id);
        self.dialect.atomic_pointer(place, scalar, self.element(place, scalar))
    }

    /// Assigns what an operation gives, or zero without doing it if the place
    /// is outside of its buffer.
    fn assign_inside(&mut self, id: ValueID, place: &MemoryPlace, operation: &str) {
        let name = self.type_name(self.kernel.scalar(id));
        let inside = match place {
            MemoryPlace::Buffer(address) => self.inside(address),
            MemoryPlace::Shared { .. } => None,
        };
        match inside {
            Some(inside) => {
                self.line(format!("{name} v{} = 0;", id.0));
                self.line(format!("if ({inside}) v{} = {operation};", id.0));
            }
            None => self.line(format!("const {name} v{} = {operation};", id.0)),
        }
    }
}
