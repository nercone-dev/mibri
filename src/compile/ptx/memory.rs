use super::{Class, Writer};
use crate::error::Result;
use crate::ir::{Access, Array, AtomicOp, Parameter, Scalar, Value};

impl Writer<'_> {
    /// The type that a scalar has in memory.
    const fn stored(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool | Scalar::U8 => "u8",
            Scalar::I8 => "s8",
            Scalar::U16 => "u16",
            Scalar::I16 => "s16",
            _ => Self::bits(scalar),
        }
    }

    /// Reads a scalar as it lies in memory: `load` writes the instruction, for a
    /// register and the type in memory.
    pub(super) fn read(&mut self, to: &str, scalar: Scalar, load: impl FnOnce(&mut Self, &str, &str)) {
        match scalar {
            // No instruction loads a predicate.
            Scalar::Bool => {
                let byte = self.register(Class::Word);
                load(self, &byte, Self::stored(scalar));
                self.line(format!("setp.ne.u32 {to}, {byte}, 0;"));
            }
            _ => load(self, to, Self::stored(scalar)),
        }
    }

    /// A value as it is stored in memory, in a register.
    fn written(&mut self, value: Value) -> String {
        let name = Self::value(value);
        match self.kernel.scalar(value) {
            Scalar::Bool => {
                let byte = self.register(Class::Word);
                self.line(format!("selp.b32 {byte}, 1, 0, {name};"));
                byte
            }
            _ => name,
        }
    }

    /// Computes the address of a scalar in a buffer.
    fn place(&mut self, access: &Access, scalar: Scalar) -> Result<String> {
        if access.checked {
            return Self::refuse("the checks of the kernel are not lowered");
        }
        let Parameter::Buffer { stride, .. } = self.kernel.parameters[access.buffer as usize] else {
            unreachable!("validated: the parameter is a buffer")
        };
        // The hardware takes no address that is not a multiple of the size.
        let bytes = scalar.bytes();
        if !stride.is_multiple_of(bytes) || !access.offset.is_multiple_of(bytes) {
            let (name, offset) = (scalar.name(), access.offset);
            return Self::refuse(format!("a {name} at byte {offset} of elements of {stride} bytes is not aligned"));
        }
        let place = self.register(Class::Long);
        let offset = access.displacement as i64 * stride as i64 + access.offset as i64;
        self.line(format!("mul.wide.u32 {place}, {}, {stride};", Self::value(access.index)));
        self.line(format!("add.s64 {place}, {place}, %b{};", access.buffer));
        if offset != 0 {
            self.line(format!("add.s64 {place}, {place}, {offset};"));
        }
        Ok(place)
    }

    pub(super) fn load(&mut self, to: &str, scalar: Scalar, access: &Access, volatile: bool) -> Result<()> {
        let place = self.place(access, scalar)?;
        let volatile = if volatile { ".volatile" } else { "" };
        self.read(to, scalar, |writer, to, kind| writer.line(format!("ld{volatile}.global.{kind} {to}, [{place}];")));
        Ok(())
    }

    pub(super) fn store(&mut self, access: &Access, value: Value) -> Result<()> {
        let scalar = self.kernel.scalar(value);
        let (place, value) = (self.place(access, scalar)?, self.written(value));
        self.line(format!("st.global.{} [{place}], {value};", Self::stored(scalar)));
        Ok(())
    }

    /// Computes the address of an element of an array.
    fn element(&mut self, array: Array, index: Value) -> String {
        let (start, place) = (self.register(Class::Long), self.register(Class::Long));
        let bytes = self.kernel.arrays[array.0 as usize].0.bytes();
        self.line(format!("mov.u64 {start}, a{};", array.0));
        self.line(format!("mul.wide.u32 {place}, {}, {bytes};", Self::value(index)));
        self.line(format!("add.u64 {place}, {place}, {start};"));
        place
    }

    pub(super) fn load_element(&mut self, to: &str, scalar: Scalar, array: Array, index: Value) {
        let place = self.element(array, index);
        self.read(to, scalar, |writer, to, kind| writer.line(format!("ld.local.{kind} {to}, [{place}];")));
    }

    pub(super) fn store_element(&mut self, array: Array, index: Value, value: Value) {
        let kind = Self::stored(self.kernel.scalar(value));
        let (place, value) = (self.element(array, index), self.written(value));
        self.line(format!("st.local.{kind} [{place}], {value};"));
    }

    pub(super) fn atomic(&mut self, to: &str, op: AtomicOp, access: &Access, value: Value) -> Result<()> {
        let scalar = self.kernel.scalar(value);
        let (place, bits) = (self.place(access, scalar)?, Self::bits(scalar));
        let (name, kind) = match op {
            // (There is none for `s64`, and the bits of the sum are the same.)
            AtomicOp::Add => ("add", Self::kind(scalar.unsigned())),
            AtomicOp::And => ("and", bits),
            AtomicOp::Or => ("or", bits),
            AtomicOp::Xor => ("xor", bits),
            AtomicOp::Min => ("min", Self::kind(scalar)),
            AtomicOp::Max => ("max", Self::kind(scalar)),
            AtomicOp::Exchange => ("exch", bits),
        };
        self.line(format!("atom.global.{name}.{kind} {to}, [{place}], {};", Self::value(value)));
        Ok(())
    }

    pub(super) fn compare_exchange(&mut self, to: &str, access: &Access, expected: Value, new: Value) -> Result<()> {
        let scalar = self.kernel.scalar(new);
        let (place, bits) = (self.place(access, scalar)?, Self::bits(scalar));
        let (expected, new) = (Self::value(expected), Self::value(new));
        self.line(format!("atom.global.cas.{bits} {to}, [{place}], {expected}, {new};"));
        Ok(())
    }
}
