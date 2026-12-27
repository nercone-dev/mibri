//! Buffers, shared memory and atomic operations.

use super::grammar::{Capability, Op as Code, Scope, StorageClass};
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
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

    /// The address of an element.
    pub(super) fn place(&mut self, address: &Address) -> ID {
        self.place_of(address, self.value(address.index))
    }

    /// The address of the element `index` in place of the address's own.
    pub(super) fn place_of(&mut self, address: &Address, index: ID) -> ID {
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

    fn buffer_pointer(&mut self, place: ID, scalar: Scalar) -> ID {
        self.storage_access(scalar);
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(StorageClass::PhysicalStorageBuffer, ty);
        self.result(Code::ConvertUToPtr, pointer, &[place])
    }

    pub(super) fn load_from(&mut self, place: ID, scalar: Scalar, stride: u32) -> ID {
        let stored = self.stored(scalar);
        let pointer = self.buffer_pointer(place, stored);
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

    pub(super) fn store_to(&mut self, place: ID, scalar: Scalar, stride: u32, mut value: ID) {
        let stored = self.stored(scalar);
        if scalar == Scalar::F16 && stored == Scalar::U16 {
            let (word, short) = (self.word_from_half(value), self.scalar_type(Scalar::U16));
            value = self.result(Code::UConvert, short, &[word]);
        }
        let pointer = self.buffer_pointer(place, stored);
        let access = self.visible(Some(Self::alignment(stored, stride)));
        self.act(Code::Store, &[vec![pointer, value], access].concat());
    }

    /// Does something with an element if it is inside. The result is zero if
    /// it is not.
    pub(super) fn guarded(
        &mut self,
        address: &Address,
        scalar: Option<Scalar>,
        f: impl FnOnce(&mut Self) -> Option<ID>,
    ) -> ID {
        let Some(bound) = address.bound else { return f(self).unwrap_or(0) };
        let bool = self.scalar_type(Scalar::Bool);
        let operands = [self.value(address.index), self.value(bound)];
        let inside = self.result(Code::ULessThan, bool, &operands);
        let result = scalar.map(|scalar| {
            let ty = self.scalar_type(scalar);
            let (variable, zero) = (self.variable(ty), self.null(ty));
            self.act(Code::Store, &[variable, zero]);
            (ty, variable)
        });
        let (then, merge) = (self.id(), self.id());
        self.act(Code::SelectionMerge, &[merge, 0]);
        self.act(Code::BranchConditional, &[inside, then, merge]);
        self.label(then);
        let value = f(self);
        if let (Some((_, variable)), Some(value)) = (result, value) {
            self.act(Code::Store, &[variable, value]);
        }
        self.jump(merge);
        self.label(merge);
        match result {
            Some((ty, variable)) => self.result(Code::Load, ty, &[variable]),
            None => 0,
        }
    }

    /// A pointer to a variable or to an element of an array.
    pub(super) fn element(&mut self, class: StorageClass, variable: ID, index: Option<ValueID>, scalar: Scalar) -> ID {
        let Some(index) = index else { return variable };
        let ty = self.scalar_type(scalar);
        let pointer = self.pointer_type(class, ty);
        self.result(Code::AccessChain, pointer, &[variable, self.value(index)])
    }

    pub(super) fn atomic(&mut self, op: &Op, id: ValueID) -> ID {
        let scalar = self.kernel.scalar(id);
        let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else {
            unreachable!("only atomic operations come here")
        };
        if scalar.size() == 8 {
            self.capability(Capability::Int64Atomics);
        }
        if self.vulkan_memory() {
            self.capability(Capability::VulkanMemoryModelDeviceScope);
        }
        match place {
            MemoryPlace::Buffer(address) => self.guarded(address, Some(scalar), |this| {
                let place = this.place(address);
                // Only additions need to know that the bits are a float.
                let adds = matches!(op, Op::Atomic { op: AtomicOp::Add, .. });
                let seen = if scalar == Scalar::F32 && !adds { Scalar::U32 } else { scalar };
                let pointer = this.buffer_pointer(place, seen);
                Some(this.atomic_at(op, pointer, scalar, seen))
            }),
            MemoryPlace::Shared { id, index } => {
                let (of, array) = self.shared[id.0 as usize];
                let pointer = self.element(StorageClass::Workgroup, array, Some(*index), of);
                self.atomic_at(op, pointer, scalar, of)
            }
        }
    }

    /// `seen` is the type behind the pointer.
    fn atomic_at(&mut self, op: &Op, pointer: ID, scalar: Scalar, seen: Scalar) -> ID {
        let ty = self.scalar_type(seen);
        let (scope, relaxed) = (self.word(Scope::Device as u32), self.word(0));
        let place = [pointer, scope, relaxed];
        let result = match op {
            Op::CompareExchange { expected, value, .. } => {
                let (expected, value) = (self.value(*expected), self.value(*value));
                let expected = self.bitcast(scalar, seen, expected);
                let value = self.bitcast(scalar, seen, value);
                let operands = [pointer, scope, relaxed, relaxed, value, expected];
                self.result(Code::AtomicCompareExchange, ty, &operands)
            }
            Op::Atomic { op, value, .. } => {
                let value = self.value(*value);
                let value = self.bitcast(scalar, seen, value);
                let signed = scalar.is_signed();
                let code = match op {
                    AtomicOp::Load => {
                        let result = self.result(Code::AtomicLoad, ty, &place);
                        return self.bitcast(seen, scalar, result);
                    }
                    AtomicOp::Store => {
                        self.act(Code::AtomicStore, &[pointer, scope, relaxed, value]);
                        return self.bitcast(seen, scalar, value);
                    }
                    AtomicOp::Add if scalar == Scalar::F32 => {
                        self.capability(Capability::AtomicFloat32AddEXT);
                        self.extensions.insert("SPV_EXT_shader_atomic_float_add");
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
                self.result(code, ty, &[pointer, scope, relaxed, value])
            }
            _ => unreachable!("only atomic operations come here"),
        };
        self.bitcast(seen, scalar, result)
    }
}
