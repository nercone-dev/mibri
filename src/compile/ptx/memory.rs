//! Buffers, shared memory, private arrays and atomic operations.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    /// The address of an element, and the predicate that says whether it is
    /// inside, written as a guard.
    pub(super) fn place(&mut self, address: &Address) -> (String, String) {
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
        (format!("{place}+{}", address.offset), guard)
    }

    fn parameter(&mut self, index: u32) -> String {
        let Parameter::Buffer { offset, .. } = self.kernel.parameters[index as usize] else {
            unreachable!("the parameter is a buffer")
        };
        let root = self.register("d");
        self.line(format!("ld.param.u64 {root}, [args+{offset}];"));
        root
    }

    /// The address of an element of a shared or private array.
    pub(super) fn element(&mut self, name: &str, index: ValueID, scalar: Scalar) -> String {
        if let Some(index) = self.constants[index.0 as usize] {
            let base = self.register("d");
            self.line(format!("mov.u64 {base}, {name};"));
            return format!("{base}+{}", index.bits * scalar.size() as u64);
        }
        let index = self.value(index);
        let (base, bytes, place) = (self.register("d"), self.register("d"), self.register("d"));
        self.line(format!("mov.u64 {base}, {name};"));
        self.line(format!("mul.wide.u32 {bytes}, {index}, {};", scalar.size()));
        self.line(format!("add.u64 {place}, {base}, {bytes};"));
        place
    }

    /// The type an element has in memory.
    fn stored(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool | Scalar::U8 => "u8",
            Scalar::I8 => "s8",
            Scalar::I16 => "s16",
            Scalar::U16 => "u16",
            Scalar::F16 => "b16",
            other => Self::held(other),
        }
    }

    pub(super) fn load(&mut self, space: &str, place: &str, to: &str, scalar: Scalar, guard: &str) {
        let ty = Self::stored(scalar);
        match scalar {
            Scalar::Bool => {
                let byte = self.register("r");
                self.line(format!("mov.b32 {byte}, 0;"));
                self.line(format!("{guard}ld.{space}.u8 {byte}, [{place}];"));
                self.line(format!("setp.ne.u32 {to}, {byte}, 0;"));
            }
            Scalar::F16 => {
                let half = self.register("h");
                self.line(format!("mov.b16 {half}, 0;"));
                self.line(format!("{guard}ld.{space}.b16 {half}, [{place}];"));
                self.line(format!("cvt.f32.f16 {to}, {half};"));
            }
            _ => {
                if !guard.is_empty() {
                    let zero = Self::literal(Constant { scalar, bits: 0 });
                    self.line(format!("mov.{} {to}, {zero};", Self::held(scalar)));
                }
                self.line(format!("{guard}ld.{space}.{ty} {to}, [{place}];"));
            }
        }
    }

    pub(super) fn store(&mut self, space: &str, place: &str, value: ValueID, guard: &str) {
        let scalar = self.kernel.scalar(value);
        let ty = Self::stored(scalar);
        let value = self.value(value);
        let value = match scalar {
            Scalar::Bool => self.number_of(&value),
            Scalar::F16 => self.half(&value),
            _ => value,
        };
        self.line(format!("{guard}st.{space}.{ty} [{place}], {value};"));
    }

    pub(super) fn atomic(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else {
            unreachable!("only atomic operations come here")
        };
        let (space, place, guard) = match place {
            MemoryPlace::Buffer(address) => {
                let (place, guard) = self.place(address);
                ("global", place, guard)
            }
            MemoryPlace::Shared { id, index } => {
                ("shared", self.element(&format!("s{}", id.0), *index, scalar), String::new())
            }
        };
        let to = format!("%v{}", id.0);
        if !guard.is_empty() {
            let zero = Self::literal(Constant { scalar, bits: 0 });
            self.line(format!("mov.{} {to}, {zero};", Self::held(scalar)));
        }
        let (ty, bits) = (Self::held(scalar), Self::untyped(scalar));
        // Sums of signed numbers have the same bits, but no instruction for 64.
        let sum = if scalar.is_float() { ty } else { ["u32", "u64"][(scalar.size() == 8) as usize] };
        match op {
            Op::CompareExchange { expected, value, .. } => {
                let (expected, value) = (self.value(*expected), self.value(*value));
                self.line(format!("{guard}atom.{space}.cas.{bits} {to}, [{place}], {expected}, {value};"));
            }
            Op::Atomic { op, value, .. } => {
                let mut value = self.value(*value);
                let (name, ty) = match op {
                    AtomicOp::Load => {
                        self.line(format!("{guard}ld.volatile.{space}.{ty} {to}, [{place}];"));
                        return;
                    }
                    AtomicOp::Store => {
                        self.line(format!("{guard}st.volatile.{space}.{ty} [{place}], {value};"));
                        return;
                    }
                    AtomicOp::Sub => {
                        let negative = self.register(Self::class(scalar));
                        let signed = if scalar.is_float() { ty } else { ["s32", "s64"][(scalar.size() == 8) as usize] };
                        self.line(format!("neg.{signed} {negative}, {value};"));
                        value = negative;
                        ("add", sum)
                    }
                    AtomicOp::Add => ("add", sum),
                    AtomicOp::Min => ("min", ty),
                    AtomicOp::Max => ("max", ty),
                    AtomicOp::And => ("and", bits),
                    AtomicOp::Or => ("or", bits),
                    AtomicOp::Xor => ("xor", bits),
                    AtomicOp::Exchange => ("exch", bits),
                };
                self.line(format!("{guard}atom.{space}.{name}.{ty} {to}, [{place}], {value};"));
            }
            _ => {}
        }
    }
}
