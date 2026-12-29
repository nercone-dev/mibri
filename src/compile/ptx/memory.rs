//! Buffers, shared memory, local variables and atomic operations.

use super::PTXWriter;
use crate::ir::*;

/// Where an element is, for the instructions that access it.
pub(super) struct Element {
    pub space: &'static str,
    /// A register or a name.
    pub base: String,
    /// Bytes from there.
    pub offset: Option<u64>,
    /// What stands before instructions that are only done if the element is
    /// inside of its buffer; empty if that is not to be asked.
    pub guard: String,
}

impl Element {
    fn address(&self) -> String {
        match self.offset {
            Some(offset) => format!("{}+{offset}", self.base),
            None => self.base.clone(),
        }
    }
}

impl<'a> PTXWriter<'a> {
    fn buffer_element(&mut self, address: &Address) -> Element {
        let guard = match address.bound {
            None => String::new(),
            Some(bound) => {
                let (index, bound) = (self.value(address.index), self.operand(bound));
                let inside = self.register("p");
                self.line(format!("setp.lt.u32 {inside}, {index}, {bound};"));
                format!("@{inside} ")
            }
        };
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => self.parameter(index),
        };
        let place = self.register("d");
        match (address.base, self.constants[address.index.0 as usize]) {
            (None, Some(index)) => {
                let bytes = index.bits * address.stride as u64;
                self.line(format!("add.u64 {place}, {root}, {bytes};"));
            }
            (None, None) => {
                let (index, bytes) = (self.value(address.index), self.register("d"));
                self.line(format!("mul.wide.u32 {bytes}, {index}, {};", address.stride));
                self.line(format!("add.u64 {place}, {root}, {bytes};"));
            }
            (Some(base), _) => {
                let (base, index) = (self.value(base), self.value(address.index));
                let (wide, sum) = (self.register("d"), self.register("d"));
                self.line(format!("cvt.u64.u32 {wide}, {index};"));
                self.line(format!("add.u64 {sum}, {base}, {wide};"));
                self.line(format!("mad.lo.u64 {place}, {sum}, {}, {root};", address.stride));
            }
        }
        Element { space: "global", base: place, offset: Some(address.offset as u64), guard }
    }

    /// The address of a buffer.
    fn parameter(&mut self, index: u32) -> String {
        let Parameter::Buffer { offset, .. } = self.kernel.parameters[index as usize] else {
            unreachable!("the parameter is a buffer")
        };
        let root = self.register("d");
        self.line(format!("ld.param.u64 {root}, [args+{offset}];"));
        root
    }

    fn local_element(&mut self, id: LocalID, index: ValueID, scalar: Scalar) -> Element {
        self.array_element("local", &format!("l{}", id.0), index, scalar)
    }

    fn shared_element(&mut self, id: SharedID, index: ValueID, scalar: Scalar) -> Element {
        self.array_element("shared", &format!("s{}", id.0), index, scalar)
    }

    fn array_element(&mut self, space: &'static str, array: &str, index: ValueID, scalar: Scalar) -> Element {
        let guard = String::new();
        if let Some(index) = self.constants[index.0 as usize] {
            let base = self.register("d");
            self.line(format!("mov.u64 {base}, {array};"));
            return Element { space, base, offset: Some(index.bits * scalar.size() as u64), guard };
        }
        let index = self.value(index);
        let (start, bytes, base) = (self.register("d"), self.register("d"), self.register("d"));
        self.line(format!("mov.u64 {start}, {array};"));
        self.line(format!("mul.wide.u32 {bytes}, {index}, {};", scalar.size()));
        self.line(format!("add.u64 {base}, {start}, {bytes};"));
        Element { space, base, offset: None, guard }
    }

    /// An element of memory that invocations share.
    pub(super) fn element(&mut self, place: &MemoryPlace, scalar: Scalar) -> Element {
        match place {
            MemoryPlace::Buffer(address) => self.buffer_element(address),
            MemoryPlace::Shared { id, index } => self.shared_element(*id, *index, scalar),
        }
    }

    /// The type an element has in memory.
    fn stored(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool | Scalar::U8 => "u8",
            Scalar::I8 => "s8",
            Scalar::I16 => "s16",
            Scalar::U16 => "u16",
            Scalar::F16 => "b16",
            other => Self::type_name(other),
        }
    }

    /// Loads an element, or zero if it is outside.
    pub(super) fn load_from(&mut self, to: &str, scalar: Scalar, element: &Element) {
        let (address, ty) = (element.address(), Self::stored(scalar));
        let Element { space, guard, .. } = element;
        match scalar {
            Scalar::Bool => {
                let byte = self.register("r");
                self.line(format!("mov.b32 {byte}, 0;"));
                self.line(format!("{guard}ld.{space}.{ty} {byte}, [{address}];"));
                self.line(format!("setp.ne.u32 {to}, {byte}, 0;"));
            }
            Scalar::F16 => {
                let half = self.register("h");
                self.line(format!("mov.b16 {half}, 0;"));
                self.line(format!("{guard}ld.{space}.{ty} {half}, [{address}];"));
                self.line(format!("cvt.f32.f16 {to}, {half};"));
            }
            _ => {
                self.clear_if_guarded(to, scalar, element);
                self.line(format!("{guard}ld.{space}.{ty} {to}, [{address}];"));
            }
        }
    }

    /// Stores an element if it is inside.
    fn store_to(&mut self, element: &Element, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        let value = self.value(value);
        let value = match scalar {
            Scalar::Bool => self.word_from_predicate(&value),
            Scalar::F16 => self.half_bits(&value),
            _ => value,
        };
        let Element { space, guard, .. } = element;
        self.line(format!("{guard}st.{space}.{} [{}], {value};", Self::stored(scalar), element.address()));
    }

    /// Makes the result zero for the case that the element is outside.
    fn clear_if_guarded(&mut self, to: &str, scalar: Scalar, element: &Element) {
        if !element.guard.is_empty() {
            let zero = Self::literal(Constant { scalar, bits: 0 });
            self.line(format!("mov.{} {to}, {zero};", Self::type_name(scalar)));
        }
    }

    pub(super) fn load(&mut self, to: &str, scalar: Scalar, address: &Address) {
        let element = self.buffer_element(address);
        self.load_from(to, scalar, &element);
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let element = self.buffer_element(address);
        self.store_to(&element, value);
    }

    pub(super) fn load_local(&mut self, to: &str, scalar: Scalar, id: LocalID, index: Option<ValueID>) {
        match index {
            Some(index) => {
                let element = self.local_element(id, index, scalar);
                self.load_from(to, scalar, &element);
            }
            None => self.copy(to, scalar, &format!("%l{}", id.0)),
        }
    }

    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        match index {
            Some(index) => {
                let element = self.local_element(id, index, scalar);
                self.store_to(&element, value);
            }
            None => {
                let value = self.operand(value);
                self.copy(&format!("%l{}", id.0), scalar, &value);
            }
        }
    }

    fn copy(&mut self, to: &str, scalar: Scalar, from: &str) {
        if scalar == Scalar::Bool {
            self.line(format!("or.pred {to}, {from}, {from};"));
        } else {
            self.line(format!("mov.{} {to}, {from};", Self::untyped(scalar)));
        }
    }

    pub(super) fn load_shared(&mut self, to: &str, scalar: Scalar, id: SharedID, index: ValueID) {
        let element = self.shared_element(id, index, scalar);
        self.load_from(to, scalar, &element);
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let element = self.shared_element(id, index, self.kernel.scalar(value));
        self.store_to(&element, value);
    }

    pub(super) fn atomic(&mut self, to: &str, scalar: Scalar, op: AtomicOp, place: &MemoryPlace, value: ValueID) {
        let element = self.element(place, scalar);
        self.clear_if_guarded(to, scalar, &element);
        let mut value = self.value(value);
        let (address, Element { space, guard, .. }) = (element.address(), &element);
        let (ty, bits) = (Self::type_name(scalar), Self::untyped(scalar));
        // Sums of signed numbers have the same bits, but no instruction for 64.
        let sum = Self::type_name(scalar.unsigned());
        let (name, ty) = match op {
            AtomicOp::Load => return self.line(format!("{guard}ld.volatile.{space}.{ty} {to}, [{address}];")),
            AtomicOp::Store => return self.line(format!("{guard}st.volatile.{space}.{ty} [{address}], {value};")),
            AtomicOp::Add => ("add", sum),
            AtomicOp::Sub => {
                let negative = self.register(Self::class(scalar));
                self.line(format!("neg.{} {negative}, {value};", Self::signed(scalar)));
                value = negative;
                ("add", sum)
            }
            AtomicOp::Min => ("min", ty),
            AtomicOp::Max => ("max", ty),
            AtomicOp::And => ("and", bits),
            AtomicOp::Or => ("or", bits),
            AtomicOp::Xor => ("xor", bits),
            AtomicOp::Exchange => ("exch", bits),
        };
        self.line(format!("{guard}atom.{space}.{name}.{ty} {to}, [{address}], {value};"));
    }

    pub(super) fn compare_exchange(
        &mut self,
        to: &str,
        scalar: Scalar,
        place: &MemoryPlace,
        expected: ValueID,
        value: ValueID,
    ) {
        let element = self.element(place, scalar);
        self.clear_if_guarded(to, scalar, &element);
        let (expected, value) = (self.value(expected), self.value(value));
        let (address, bits) = (element.address(), Self::untyped(scalar));
        let Element { space, guard, .. } = &element;
        self.line(format!("{guard}atom.{space}.cas.{bits} {to}, [{address}], {expected}, {value};"));
    }
}
