//! Buffers, shared memory and atomic operations.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    fn device(&self) -> &'static str {
        if self.metal() { "device " } else { "" }
    }

    /// A pointer to the element an address names.
    pub(super) fn pointer(&self, address: &Address, scalar: Scalar) -> String {
        self.pointer_to(address, self.value(address.index), scalar)
    }

    /// A pointer to the element `index` in place of the address's own.
    fn pointer_to(&self, address: &Address, index: String, scalar: Scalar) -> String {
        let (space, name, wide) = (self.device(), self.type_name(scalar), self.type_name(Scalar::U64));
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
        if address.stride == scalar.size() && address.offset == 0 {
            return format!("(({space}{name}*)({root}) + {index})");
        }
        if address.stride.is_multiple_of(scalar.size()) && address.offset.is_multiple_of(scalar.size()) {
            let (stride, offset) = (address.stride / scalar.size(), address.offset / scalar.size());
            return format!("(({space}{name}*)({root}) + (({wide}){index} * {stride} + {offset}))");
        }
        format!("({space}{name}*)(({root}) + (({wide}){index} * {} + {}))", address.stride, address.offset)
    }

    fn inside(&self, address: &Address) -> Option<String> {
        address.bound.map(|bound| format!("{} < {}", self.value(address.index), self.value(bound)))
    }

    pub(super) fn argument(&self, offset: u32, scalar: Scalar) -> String {
        let name = self.type_name(scalar);
        if self.metal() {
            format!("*(constant {name}*)(args + {offset})")
        } else {
            format!("*(const {name}*)(args.bytes + {offset})")
        }
    }

    pub(super) fn load(&mut self, id: ValueID, scalar: Scalar, address: &Address) {
        let (id, name) = (id.0, self.type_name(scalar));
        let Some(inside) = self.inside(address) else {
            let pointer = self.pointer(address, scalar);
            self.line(format!("const {name} v{id} = *{pointer};"));
            return;
        };
        // Without a branch, so that loads need not wait for each
        // other: outside, element 0 is read and not used.
        let index = self.value(address.index);
        self.line(format!("const bool i{id} = {inside};"));
        let pointer = self.pointer_to(address, format!("(i{id} ? {index} : 0u)"), scalar);
        self.line(format!("const {name} x{id} = *{pointer};"));
        self.line(format!("const {name} v{id} = i{id} ? x{id} : ({name})0;"));
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let pointer = self.pointer(address, self.kernel.scalar(value));
        let store = format!("*{pointer} = {};", self.value(value));
        match self.inside(address) {
            Some(inside) => self.line(format!("if ({inside}) {store}")),
            None => self.line(store),
        }
    }

    pub(super) fn guarded_atomic(&mut self, id: ValueID, scalar: Scalar, place: &MemoryPlace, operation: &str) {
        let name = self.type_name(scalar);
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

    pub(super) fn atomic_pointer(&self, place: &MemoryPlace, scalar: Scalar) -> (&'static str, String) {
        match place {
            MemoryPlace::Buffer(address) => ("device", self.pointer(address, scalar)),
            MemoryPlace::Shared { id, index } => ("threadgroup", format!("(s{} + {})", id.0, self.value(*index))),
        }
    }

    pub(super) fn atomic(&self, op: AtomicOp, place: &MemoryPlace, scalar: Scalar, value: ValueID) -> String {
        let (space, pointer) = self.atomic_pointer(place, scalar);
        let value = self.value(value);
        let name = match op {
            AtomicOp::Load => "load",
            AtomicOp::Store => "store",
            AtomicOp::Add => "fetch_add",
            AtomicOp::Sub => "fetch_sub",
            AtomicOp::Min => "fetch_min",
            AtomicOp::Max => "fetch_max",
            AtomicOp::And => "fetch_and",
            AtomicOp::Or => "fetch_or",
            AtomicOp::Xor => "fetch_xor",
            AtomicOp::Exchange => "exchange",
        };
        if self.metal() {
            let pointer = format!("({space} atomic_{}*){pointer}", self.type_name(scalar));
            return match op {
                AtomicOp::Load => format!("atomic_load_explicit({pointer}, memory_order_relaxed)"),
                AtomicOp::Store => {
                    format!("(atomic_store_explicit({pointer}, {value}, memory_order_relaxed), {value})")
                }
                _ => format!("atomic_{name}_explicit({pointer}, {value}, memory_order_relaxed)"),
            };
        }
        let order = "__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT";
        match op {
            AtomicOp::Load => format!("__hip_atomic_load({pointer}, {order})"),
            AtomicOp::Store => format!("(__hip_atomic_store({pointer}, {value}, {order}), {value})"),
            _ => format!("__hip_atomic_{name}({pointer}, {value}, {order})"),
        }
    }
}
