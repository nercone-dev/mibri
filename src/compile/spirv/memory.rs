use super::grammar::{Capability, Decoration, Op, StorageClass, Word};
use super::{Type, Writer};
use crate::error::Result;
use crate::ir::{Access, Array, AtomicOp, Axis, Local, Parameter, Scalar, Value};

/// Arguments, buffers, variables and arrays.
impl Writer<'_> {
    /// Declares the variables and arrays of the kernel. All start as zero.
    pub(super) fn declare(&mut self) {
        let kernel = self.kernel;
        for scalar in &kernel.locals {
            let (ty, zero) = (self.scalar(*scalar), self.constant(*scalar, 0));
            let variable = self.variable(ty, Some(zero));
            self.locals.push(variable);
        }
        for (scalar, length) in &kernel.arrays {
            let element = self.scalar(*scalar);
            let ty = self.module.type_id(Type::Array { element, length: *length });
            let zero = self.module.zero(ty);
            let variable = self.variable(ty, Some(zero));
            self.arrays.push(variable);
        }
    }

    /// A slot of the arguments, which is read once before the body.
    fn slot(&mut self, number: u32) -> u32 {
        if let Some(id) = self.loaded.get(&number) {
            return *id;
        }
        let id = self.at_start(|writer| {
            let (wide, block) = (writer.scalar(Scalar::U64), writer.arguments());
            let offset = writer.constant(Scalar::U64, number as u64 * 8);
            let address = writer.result(Op::IAdd, wide, &[block, offset]);
            writer.load_at(address, Scalar::U64, 8, false)
        });
        self.loaded.insert(number, id);
        id
    }

    /// The address of the arguments: the push constant. Called at the start.
    fn arguments(&mut self) -> u32 {
        if let Some(id) = self.arguments {
            return id;
        }
        let wide = self.scalar(Scalar::U64);
        let block = self.module.type_id(Type::Block(wide));
        let variable = self.module.variable(StorageClass::PushConstant, block);
        let pointer = self.module.type_id(Type::Pointer(StorageClass::PushConstant, wide));
        let zero = self.constant(Scalar::U32, 0);
        let place = self.result(Op::AccessChain, pointer, &[variable, zero]);
        let id = self.result(Op::Load, wide, &[place]);
        self.arguments = Some(id);
        id
    }

    /// A half of a slot as a `u32`.
    pub(super) fn half(&mut self, slot: u32, high: bool) -> u32 {
        let (wide, word) = (self.scalar(Scalar::U64), self.scalar(Scalar::U32));
        let mut value = self.slot(slot);
        if high {
            let distance = self.constant(Scalar::U64, 32);
            value = self.result(Op::ShiftRightLogical, wide, &[value, distance]);
        }
        self.result(Op::UConvert, word, &[value])
    }

    /// The argument of a parameter that is a value: the low bits of its slot.
    pub(super) fn parameter(&mut self, parameter: u32, scalar: Scalar) -> Result<u32> {
        let (Some(Parameter::Value(_)), Some(slot)) =
            (self.kernel.parameters.get(parameter as usize), self.slots.get(parameter as usize).copied())
        else {
            return Self::refuse("a parameter is no value");
        };
        let (bits, ty) = (self.slot(slot), self.scalar(scalar));
        let narrow = self.scalar(scalar.unsigned());
        Ok(match scalar {
            Scalar::Bool => {
                let (wide, one, zero) =
                    (self.scalar(Scalar::U64), self.constant(Scalar::U64, 1), self.constant(Scalar::U64, 0));
                let bit = self.result(Op::BitwiseAnd, wide, &[bits, one]);
                self.result(Op::INotEqual, ty, &[bit, zero])
            }
            Scalar::U64 | Scalar::I64 => bits,
            Scalar::F64 => self.result(Op::Bitcast, ty, &[bits]),
            Scalar::F32 => {
                let bits = self.result(Op::UConvert, narrow, &[bits]);
                self.result(Op::Bitcast, ty, &[bits])
            }
            _ => self.result(Op::UConvert, ty, &[bits]),
        })
    }

    /// The position that the device gives along an axis.
    pub(super) fn position(&mut self, axis: Axis) -> u32 {
        let (word, vector) = (self.scalar(Scalar::U32), self.module.type_id(Type::Vector));
        let position = match self.position {
            Some(position) => position,
            None => {
                let variable = self.module.variable(StorageClass::Input, vector);
                self.module.decorate(variable, Decoration::BuiltIn, &[Word::BUILTIN_GLOBAL_INVOCATION_ID]);
                let position = self.at_start(|writer| writer.result(Op::Load, vector, &[variable]));
                *self.position.insert(position)
            }
        };
        self.result(Op::CompositeExtract, word, &[position, axis as u32])
    }

    /// Whether the invocation is one of the grid. The device starts whole
    /// workgroups, so the last one along x may reach beyond.
    pub(super) fn inside(&mut self) -> u32 {
        let (word, bool) = (self.scalar(Scalar::U32), self.scalar(Scalar::Bool));
        let (size, base, position) = (self.size(Axis::X), self.base(Axis::X), self.position(Axis::X));
        // (Not the position plus the base: that sum could wrap.)
        let left = self.result(Op::ISub, word, &[size, base]);
        self.result(Op::ULessThan, bool, &[position, left])
    }

    /// The address of a scalar in a buffer, and what the address is a multiple of
    /// for sure.
    pub(super) fn place(&mut self, access: &Access, scalar: Scalar) -> Result<(u32, u32)> {
        let (Some(Parameter::Buffer { stride, .. }), Some(slot)) =
            (self.kernel.parameters.get(access.buffer as usize), self.slots.get(access.buffer as usize).copied())
        else {
            return Self::refuse("a parameter is no buffer");
        };
        if access.checked {
            return Self::refuse("the checks of the kernel are not lowered");
        }
        if scalar == Scalar::Bool {
            return Self::refuse("buffers hold no bool");
        }
        let (stride, wide) = (*stride, self.scalar(Scalar::U64));
        let (base, index) = (self.slot(slot), self.value(access.index)?);
        let mut bytes = self.result(Op::UConvert, wide, &[index]);
        if access.displacement != 0 {
            // (The sum does not wrap, so adding the bits of a negative number
            // subtracts.)
            let displacement = self.constant(Scalar::U64, access.displacement as i64 as u64);
            bytes = self.result(Op::IAdd, wide, &[bytes, displacement]);
        }
        if stride != 1 {
            let stride = self.constant(Scalar::U64, stride as u64);
            bytes = self.result(Op::IMul, wide, &[bytes, stride]);
        }
        let mut address = self.result(Op::IAdd, wide, &[base, bytes]);
        if access.offset != 0 {
            let offset = self.constant(Scalar::U64, access.offset as u64);
            address = self.result(Op::IAdd, wide, &[address, offset]);
        }
        // Buffers start at multiples of the largest scalar, and slices at
        // multiples of the stride.
        let steps = (stride | access.offset | scalar.bytes()).trailing_zeros();
        Ok((address, 1 << steps))
    }

    fn pointer(&mut self, address: u32, scalar: Scalar) -> u32 {
        let ty = self.scalar(scalar);
        let pointer = self.module.type_id(Type::Pointer(StorageClass::PhysicalStorageBuffer, ty));
        self.result(Op::ConvertUToPtr, pointer, &[address])
    }

    /// Reads a scalar at an address. A `volatile` read is one that the driver must
    /// neither repeat nor join with another one.
    pub(super) fn load_at(&mut self, address: u32, scalar: Scalar, alignment: u32, volatile: bool) -> u32 {
        let (ty, pointer) = (self.scalar(scalar), self.pointer(address, scalar));
        let access = Word::ACCESS_ALIGNED | if volatile { Word::ACCESS_VOLATILE } else { 0 };
        self.result(Op::Load, ty, &[pointer, access, alignment])
    }

    pub(super) fn store(&mut self, access: &Access, value: Value) -> Result<()> {
        let scalar = self.kernel.scalar(value);
        let (address, alignment) = self.place(access, scalar)?;
        let (pointer, value) = (self.pointer(address, scalar), self.value(value)?);
        self.code.push(Op::Store, &[pointer, value, Word::ACCESS_ALIGNED, alignment]);
        Ok(())
    }

    fn local(&self, local: Local) -> Result<(u32, Scalar)> {
        match (self.locals.get(local.0 as usize), self.kernel.locals.get(local.0 as usize)) {
            (Some(variable), Some(scalar)) => Ok((*variable, *scalar)),
            _ => Self::refuse("a variable does not exist"),
        }
    }

    pub(super) fn load_local(&mut self, local: Local) -> Result<u32> {
        let (variable, scalar) = self.local(local)?;
        let ty = self.scalar(scalar);
        Ok(self.result(Op::Load, ty, &[variable]))
    }

    pub(super) fn store_local(&mut self, local: Local, value: Value) -> Result<()> {
        let ((variable, _), value) = (self.local(local)?, self.value(value)?);
        self.code.push(Op::Store, &[variable, value]);
        Ok(())
    }

    /// A pointer to an element of an array, and the type of the element.
    fn element(&mut self, array: Array, index: Value, checked: bool) -> Result<(u32, u32)> {
        let (Some(variable), Some((scalar, _))) =
            (self.arrays.get(array.0 as usize).copied(), self.kernel.arrays.get(array.0 as usize))
        else {
            return Self::refuse("an array does not exist");
        };
        if checked {
            return Self::refuse("the checks of the kernel are not lowered");
        }
        let (ty, index) = (self.scalar(*scalar), self.value(index)?);
        let pointer = self.module.type_id(Type::Pointer(StorageClass::Function, ty));
        Ok((self.result(Op::AccessChain, pointer, &[variable, index]), ty))
    }

    pub(super) fn load_element(&mut self, array: Array, index: Value, checked: bool) -> Result<u32> {
        let (place, ty) = self.element(array, index, checked)?;
        Ok(self.result(Op::Load, ty, &[place]))
    }

    pub(super) fn store_element(&mut self, array: Array, index: Value, value: Value, checked: bool) -> Result<()> {
        let ((place, _), value) = (self.element(array, index, checked)?, self.value(value)?);
        self.code.push(Op::Store, &[place, value]);
        Ok(())
    }

    /// A pointer for an atomic operation on a scalar of `held`, an integer type of
    /// 32 or 64 bits.
    fn atomic_place(&mut self, access: &Access, held: Scalar) -> Result<u32> {
        let (address, alignment) = self.place(access, held)?;
        if !matches!(held.bytes(), 4 | 8) {
            return Self::refuse("atomic operations exist for 32 and 64 bits");
        }
        if alignment < held.bytes() {
            // Nothing says what a device does with one that lies across words.
            return Self::refuse("atomic operations take scalars at multiples of their size");
        }
        if held.bytes() == 8 {
            self.module.capability(Capability::Int64Atomics);
        }
        Ok(self.pointer(address, held))
    }

    pub(super) fn atomic(&mut self, op: AtomicOp, access: &Access, value: Value) -> Result<u32> {
        let scalar = self.kernel.scalar(value);
        if !scalar.is_integer() {
            return Self::refuse("this atomic operation exists for integers");
        }
        let (pointer, value, ty) = (self.atomic_place(access, scalar)?, self.value(value)?, self.scalar(scalar));
        let code = match (op, scalar.is_signed()) {
            (AtomicOp::Add, _) => Op::AtomicIAdd,
            (AtomicOp::And, _) => Op::AtomicAnd,
            (AtomicOp::Or, _) => Op::AtomicOr,
            (AtomicOp::Xor, _) => Op::AtomicXor,
            (AtomicOp::Min, true) => Op::AtomicSMin,
            (AtomicOp::Min, false) => Op::AtomicUMin,
            (AtomicOp::Max, true) => Op::AtomicSMax,
            (AtomicOp::Max, false) => Op::AtomicUMax,
            (AtomicOp::Exchange, _) => Op::AtomicExchange,
        };
        let (scope, semantics) = self.atomic_scope();
        Ok(self.result(code, ty, &[pointer, scope, semantics, value]))
    }

    /// Compares and exchanges the bits, also of floats.
    pub(super) fn compare_exchange(&mut self, access: &Access, expected: Value, new: Value) -> Result<u32> {
        let scalar = self.kernel.scalar(new);
        if scalar == Scalar::Bool || self.kernel.scalar(expected) != scalar {
            return Self::refuse("an exchange takes two values of one type of numbers");
        }
        let held = scalar.unsigned();
        let (pointer, ty) = (self.atomic_place(access, held)?, self.scalar(held));
        let (expected, new) = (self.value(expected)?, self.value(new)?);
        let (expected, new) = (self.bitcast(scalar, held, expected), self.bitcast(scalar, held, new));
        let (scope, semantics) = self.atomic_scope();
        let old = self.result(Op::AtomicCompareExchange, ty, &[pointer, scope, semantics, semantics, new, expected]);
        Ok(self.bitcast(held, scalar, old))
    }

    /// The operands that say whom an atomic operation is atomic for, and that it
    /// orders nothing else.
    fn atomic_scope(&mut self) -> (u32, u32) {
        (self.constant(Scalar::U32, Word::SCOPE_DEVICE as u64), self.constant(Scalar::U32, Word::SEMANTICS_NONE as u64))
    }
}
