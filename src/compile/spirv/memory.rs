//! Buffers, shared memory, local variables and atomic operations.

use super::grammar::{Capability, Op as Code, Scope, StorageClass};
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    /// The address of an element of a buffer, as a number.
    pub(super) fn buffer_element(&mut self, address: &Address) -> ID {
        self.buffer_element_at(address, self.value(address.index))
    }

    /// The address of the element `index` in place of the address's own.
    fn buffer_element_at(&mut self, address: &Address, index: ID) -> ID {
        let wide = self.scalar_type(Scalar::U64);
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => match self.parameters[index as usize] {
                Some(root) => root,
                None => unreachable!("the parameter is a buffer"),
            },
        };
        let mut index = self.result(Code::UConvert, wide, &[index]);
        if let Some(base) = address.base {
            index = self.result(Code::IAdd, wide, &[self.value(base), index]);
        }
        let stride = self.integer(Scalar::U64, address.stride as i128);
        let bytes = self.result(Code::IMul, wide, &[index, stride]);
        let mut place = self.result(Code::IAdd, wide, &[root, bytes]);
        if address.offset > 0 {
            let offset = self.integer(Scalar::U64, address.offset as i128);
            place = self.result(Code::IAdd, wide, &[place, offset]);
        }
        place
    }

    /// A pointer to a variable or to an element of an array.
    pub(super) fn variable_element(
        &mut self,
        class: StorageClass,
        variable: ID,
        index: Option<ValueID>,
        scalar: Scalar,
    ) -> ID {
        let Some(index) = index else { return variable };
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(class, ty);
        self.result(Code::AccessChain, pointer, &[variable, self.value(index)])
    }

    /// Matrices ask for Vulkan's own memory model, where memory that others
    /// see has to be marked.
    pub(super) fn vulkan_memory(&self) -> bool {
        !self.kernel.tiles.is_empty()
    }

    /// How memory that others see is accessed. The alignment is only given for
    /// addresses.
    pub(super) fn visible(&self, alignment: Option<u32>) -> Vec<u32> {
        let mut access = 0;
        if self.vulkan_memory() {
            access |= grammar::MemoryAccess::NON_PRIVATE_POINTER;
        }
        if alignment.is_some() {
            access |= grammar::MemoryAccess::ALIGNED;
        }
        if access == 0 { Vec::new() } else { std::iter::once(access).chain(alignment).collect() }
    }

    /// Asks for what access to elements of this size takes.
    pub(super) fn storage_access(&mut self, scalar: Scalar) {
        match scalar.size() {
            1 => self.capability(Capability::StorageBuffer8BitAccess),
            2 => self.capability(Capability::StorageBuffer16BitAccess),
            _ => {}
        }
    }

    /// The type an element is in memory, whose halves are kept as bits if
    /// kernels cannot compute with them.
    fn stored(&self, scalar: Scalar) -> Scalar {
        match (scalar, self.held(scalar)) {
            (Scalar::F16, Scalar::F32) => Scalar::U16,
            (_, held) => held,
        }
    }

    fn alignment(scalar: Scalar, stride: u32) -> u32 {
        if stride.is_multiple_of(scalar.size()) { scalar.size() } else { 1 }
    }

    /// A pointer to an element at an address.
    fn buffer_pointer(&mut self, address: ID, scalar: Scalar) -> ID {
        self.storage_access(scalar);
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(StorageClass::PhysicalStorageBuffer, ty);
        self.result(Code::ConvertUToPtr, pointer, &[address])
    }

    pub(super) fn load_from(&mut self, address: ID, scalar: Scalar, stride: u32) -> ID {
        let stored = self.stored(scalar);
        let pointer = self.buffer_pointer(address, stored);
        let ty = self.scalar_type(stored);
        let access = self.visible(Some(Self::alignment(stored, stride)));
        let value = self.result(Code::Load, ty, &[vec![pointer], access].concat());
        if scalar == Scalar::F16 && stored == Scalar::U16 {
            let word = self.scalar_type(Scalar::U32);
            let word = self.result(Code::UConvert, word, &[value]);
            return self.half_from_word(word);
        }
        value
    }

    fn store_to(&mut self, address: ID, scalar: Scalar, stride: u32, mut value: ID) {
        let stored = self.stored(scalar);
        if scalar == Scalar::F16 && stored == Scalar::U16 {
            let (word, short) = (self.word_from_half(value), self.scalar_type(Scalar::U16));
            value = self.result(Code::UConvert, short, &[word]);
        }
        let pointer = self.buffer_pointer(address, stored);
        let access = self.visible(Some(Self::alignment(stored, stride)));
        self.act(Code::Store, &[vec![pointer, value], access].concat());
    }

    /// The condition for the element to exist, if that is to be asked.
    fn inside(&mut self, address: &Address) -> Option<ID> {
        let operands = [self.value(address.index), self.value(address.bound?)];
        let bool = self.scalar_type(Scalar::Bool);
        Some(self.result(Code::ULessThan, bool, &operands))
    }

    pub(super) fn load(&mut self, scalar: Scalar, address: &Address) -> ID {
        let Some(bound) = address.bound else {
            let place = self.buffer_element(address);
            return self.load_from(place, scalar, address.stride);
        };
        // Without a branch, so that loads need not wait for each
        // other: outside, element 0 is read and not used.
        let ty = self.scalar_type(scalar);
        let (bool, word) = (self.scalar_type(Scalar::Bool), self.scalar_type(Scalar::U32));
        let (index, bound, zero) = (self.value(address.index), self.value(bound), self.word(0));
        let inside = self.result(Code::ULessThan, bool, &[index, bound]);
        let index = self.result(Code::Select, word, &[inside, index, zero]);
        let place = self.buffer_element_at(address, index);
        let value = self.load_from(place, scalar, address.stride);
        let zero = self.null(ty);
        self.result(Code::Select, ty, &[inside, value, zero])
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let store = |this: &mut Self| {
            let place = this.buffer_element(address);
            this.store_to(place, this.kernel.scalar(value), address.stride, this.value(value));
        };
        match self.inside(address) {
            Some(inside) => self.only_if(inside, store),
            None => store(self),
        }
    }

    pub(super) fn load_local(&mut self, scalar: Scalar, id: LocalID, index: Option<ValueID>) -> ID {
        let ty = self.scalar_type(scalar);
        let place = self.variable_element(StorageClass::Function, self.locals[id.0 as usize], index, scalar);
        self.result(Code::Load, ty, &[place])
    }

    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        let place = self.variable_element(StorageClass::Function, self.locals[id.0 as usize], index, scalar);
        self.act(Code::Store, &[place, self.value(value)]);
    }

    pub(super) fn load_shared(&mut self, scalar: Scalar, id: SharedID, index: ValueID) -> ID {
        let (held, array) = self.shared[id.0 as usize];
        let place = self.variable_element(StorageClass::Workgroup, array, Some(index), held);
        let ty = self.scalar_type(held);
        let value = self.result(Code::Load, ty, &[vec![place], self.visible(None)].concat());
        self.bitcast(held, scalar, value)
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (held, array) = self.shared[id.0 as usize];
        let place = self.variable_element(StorageClass::Workgroup, array, Some(index), held);
        let value = self.bitcast(self.kernel.scalar(value), held, self.value(value));
        self.act(Code::Store, &[vec![place, value], self.visible(None)].concat());
    }

    /// Whether a shared array of `f32` is declared as `u32`, for atomic
    /// operations the device does not have.
    pub(super) fn holds_bits(&self, id: SharedID) -> bool {
        self.kernel.shared[id.0 as usize].scalar == Scalar::F32
            && !self.options.shared_float_atomics
            && self.kernel.uses(&|op| {
                let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else { return false };
                matches!(place, MemoryPlace::Shared { id: used, .. } if *used == id)
            })
    }

    pub(super) fn atomic(&mut self, scalar: Scalar, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> ID {
        // Only additions need to know that the bits are a float.
        let held = if scalar == Scalar::F32 && op != AtomicOp::Add { Scalar::U32 } else { scalar };
        self.with_atomic(scalar, place, held, |this, pointer, held| {
            let ty = this.scalar_type(held);
            let (scope, relaxed) = (this.word(Scope::Device as u32), this.word(0));
            let value = this.bitcast(scalar, held, this.value(value));
            let signed = scalar.is_signed();
            let code = match op {
                AtomicOp::Load => return this.result(Code::AtomicLoad, ty, &[pointer, scope, relaxed]),
                AtomicOp::Store => {
                    this.act(Code::AtomicStore, &[pointer, scope, relaxed, value]);
                    return value;
                }
                AtomicOp::Add if scalar == Scalar::F32 => {
                    this.capability(Capability::AtomicFloat32AddEXT);
                    this.extensions.insert("SPV_EXT_shader_atomic_float_add");
                    Code::AtomicFAddEXT
                }
                AtomicOp::Add => Code::AtomicIAdd,
                AtomicOp::Sub => Code::AtomicISub,
                AtomicOp::Min if signed => Code::AtomicSMin,
                AtomicOp::Min => Code::AtomicUMin,
                AtomicOp::Max if signed => Code::AtomicSMax,
                AtomicOp::Max => Code::AtomicUMax,
                AtomicOp::And => Code::AtomicAnd,
                AtomicOp::Or => Code::AtomicOr,
                AtomicOp::Xor => Code::AtomicXor,
                AtomicOp::Exchange => Code::AtomicExchange,
            };
            this.result(code, ty, &[pointer, scope, relaxed, value])
        })
    }

    pub(super) fn compare_exchange(
        &mut self,
        scalar: Scalar,
        place: &MemoryPlace,
        expected: ValueID,
        value: ValueID,
    ) -> ID {
        let held = if scalar == Scalar::F32 { Scalar::U32 } else { scalar };
        self.with_atomic(scalar, place, held, |this, pointer, held| {
            let ty = this.scalar_type(held);
            let (scope, relaxed) = (this.word(Scope::Device as u32), this.word(0));
            let expected = this.bitcast(scalar, held, this.value(expected));
            let value = this.bitcast(scalar, held, this.value(value));
            let operands = [pointer, scope, relaxed, relaxed, value, expected];
            this.result(Code::AtomicCompareExchange, ty, &operands)
        })
    }

    /// Calls `operate` with a pointer to an element and the type behind it,
    /// which is `held` in buffers and what was declared in shared memory. Gives
    /// what that returns, or zero without doing it if the element is outside.
    fn with_atomic(
        &mut self,
        scalar: Scalar,
        place: &MemoryPlace,
        held: Scalar,
        operate: impl FnOnce(&mut Self, ID, Scalar) -> ID,
    ) -> ID {
        if scalar.size() == 8 {
            self.capability(Capability::Int64Atomics);
        }
        if self.vulkan_memory() {
            self.capability(Capability::VulkanMemoryModelDeviceScope);
        }
        let address = match place {
            MemoryPlace::Buffer(address) => address,
            MemoryPlace::Shared { id, index } => {
                let (held, array) = self.shared[id.0 as usize];
                let pointer = self.variable_element(StorageClass::Workgroup, array, Some(*index), held);
                let result = operate(self, pointer, held);
                return self.bitcast(held, scalar, result);
            }
        };
        let operate = |this: &mut Self| {
            let place = this.buffer_element(address);
            let pointer = this.buffer_pointer(place, held);
            let result = operate(this, pointer, held);
            this.bitcast(held, scalar, result)
        };
        let Some(inside) = self.inside(address) else { return operate(self) };
        let ty = self.scalar_type(scalar);
        let (variable, zero) = (self.variable(ty), self.null(ty));
        self.act(Code::Store, &[variable, zero]);
        self.only_if(inside, |this| {
            let result = operate(this);
            this.act(Code::Store, &[variable, result]);
        });
        self.result(Code::Load, ty, &[variable])
    }
}
