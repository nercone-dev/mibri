use super::helper::Helper;
use super::{Frame, Label, Machine, Place, Register, Wides};
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, BinaryOp, Scalar, UnaryOp};
use std::sync::OnceLock;

/// The fixed bits of the instructions that [`AArch32`] writes, without the
/// condition under which they act. Registers and numbers are put into them.
struct Opcode;

impl Opcode {
    /// Operations of two registers, the second of which may be shifted: by a
    /// number, which goes to bit 7. `SUBS` and `ADDS` set the flags.
    const AND: u32 = 0x0000_0000;
    const EOR: u32 = 0x0020_0000;
    const SUB: u32 = 0x0040_0000;
    const SUBS: u32 = 0x0050_0000;
    const ADD: u32 = 0x0080_0000;
    const ADDS: u32 = 0x0090_0000;
    /// With what the last addition or subtraction carried.
    const ADC: u32 = 0x00A0_0000;
    const SBC: u32 = 0x00C0_0000;
    const SBCS: u32 = 0x00D0_0000;
    const CMP: u32 = 0x0150_0000;
    const ORR: u32 = 0x0180_0000;
    const ORRS: u32 = 0x0190_0000;
    /// These read one register only.
    const MOV: u32 = 0x01A0_0000;
    const MVN: u32 = 0x01E0_0000;
    /// Makes the second operand of an operation a number of 8 bits, which bits 8
    /// to 11 turn to the right by twice as many bits.
    const NUMBER: u32 = 0x0200_0000;
    /// `number - a`, and the same with what was carried.
    const RSB_NUMBER: u32 = 0x0260_0000;
    const RSBS_NUMBER: u32 = 0x0270_0000;
    const RSC_NUMBER: u32 = 0x02E0_0000;
    /// The low half of a register with zeros above, and the high half.
    const MOVW: u32 = 0x0300_0000;
    const MOVT: u32 = 0x0340_0000;
    /// Ways to shift, by a number or by a register (`BY_REGISTER`), whose low byte
    /// counts.
    const LSL: u32 = 0 << 5;
    const LSR: u32 = 1 << 5;
    const ASR: u32 = 2 << 5;
    const BY_REGISTER: u32 = 1 << 4;

    /// Products: `to` is at bit 16, and the operands at 0 and 8.
    const MUL: u32 = 0x0000_0090;
    /// `c + a * b`, and `c - a * b`, with `c` at bit 12.
    const MLA: u32 = 0x0020_0090;
    const MLS: u32 = 0x0060_0090;
    /// The whole product without a sign: its low half to the register at bit 12.
    const UMULL: u32 = 0x0080_0090;
    const SDIV: u32 = 0x0710_F010;
    const UDIV: u32 = 0x0730_F010;
    const CLZ: u32 = 0x016F_0F10;
    const RBIT: u32 = 0x06FF_0F30;
    /// Small integers with zeros or with their sign above.
    const UXTB: u32 = 0x06EF_0070;
    const UXTH: u32 = 0x06FF_0070;
    const SXTB: u32 = 0x06AF_0070;
    const SXTH: u32 = 0x06BF_0070;
    /// The nearest number of so many bits, with a sign (one less than the bits goes
    /// to bit 16) and without one (the bits go there).
    const SSAT: u32 = 0x06A0_0010;
    const USAT: u32 = 0x06E0_0010;

    const B: u32 = 0x0A00_0000;
    const BLX: u32 = 0x012F_FF30;
    /// A store at a base plus a number of up to 12 bits, and at a base plus a
    /// register that may be shifted. `BYTE` makes it one of a byte, and `LOAD` a
    /// load.
    const STR: u32 = 0x0580_0000;
    const STR_INDEXED: u32 = 0x0780_0000;
    const BYTE: u32 = 1 << 22;
    const LOAD: u32 = 1 << 20;
    /// The same for 16 bits, with a number of up to 8 bits in two parts, or with a
    /// register as it is.
    const STRH: u32 = 0x01C0_00B0;
    const STRH_INDEXED: u32 = 0x0180_00B0;
    /// Stores registers below the stack pointer, which then points there, and loads
    /// them back. Bit `n` is for the register `n`.
    const PUSH: u32 = 0x092D_0000;
    const POP: u32 = 0x08BD_0000;
    /// A load that watches the address, and a store that only happens if nothing
    /// else wrote there since. `LONG` makes them ones of two registers.
    const LDREX: u32 = 0x0190_0F9F;
    const STREX: u32 = 0x0180_0F90;
    const LONG: u32 = 1 << 21;

    /// Makes an instruction for floats work on `f64` instead of `f32`.
    const DOUBLE: u32 = 1 << 8;
    /// Loads and stores of a float at a base plus or minus (without `UP`) a number
    /// of words.
    const VSTR: u32 = 0x0D00_0A00;
    const UP: u32 = 1 << 23;
    /// As `PUSH` and `POP`, for registers of 64 bits that follow each other. The first
    /// one goes to bit 12, and the number of words to bit 0.
    const VPUSH: u32 = 0x0D2D_0B00;
    const VPOP: u32 = 0x0CBD_0B00;
    const VMOV: u32 = 0x0EB0_0A40;
    const VABS: u32 = 0x0EB0_0AC0;
    const VNEG: u32 = 0x0EB1_0A40;
    const VSQRT: u32 = 0x0EB1_0AC0;
    const VADD: u32 = 0x0E30_0A00;
    const VSUB: u32 = 0x0E30_0A40;
    const VMUL: u32 = 0x0E20_0A00;
    const VDIV: u32 = 0x0E80_0A00;
    const VCMP: u32 = 0x0EB4_0A40;
    /// The flags of the last comparison of floats, for the conditions.
    const VMRS: u32 = 0x0EF1_FA10;
    /// To the other type of float. `DOUBLE` is for the operand.
    const VCVT: u32 = 0x0EB7_0AC0;
    /// From an integer in a register for floats, with a sign and without one.
    const VCVT_FROM_SIGNED: u32 = 0x0EB8_0AC0;
    const VCVT_FROM_UNSIGNED: u32 = 0x0EB8_0A40;
    /// To an integer towards zero: saturates, and gives zero for a NaN.
    const VCVT_TO_SIGNED: u32 = 0x0EBD_0AC0;
    const VCVT_TO_UNSIGNED: u32 = 0x0EBC_0AC0;
    /// 32 bits from an integer, and back; and 64 bits from two, and back.
    const VMOV_FROM_INTEGER: u32 = 0x0E00_0A10;
    const VMOV_TO_INTEGER: u32 = 0x0E10_0A10;
    const VMOV_FROM_INTEGERS: u32 = 0x0C40_0B10;
    const VMOV_TO_INTEGERS: u32 = 0x0C50_0B10;
    /// Round to an integer: to the nearest and even, up, down, and to zero. All
    /// without a condition, but for the last. (ARMv8)
    const VRINTN: u32 = 0xFEB9_0A40;
    const VRINTP: u32 = 0xFEBA_0A40;
    const VRINTM: u32 = 0xFEBB_0A40;
    const VRINTZ: u32 = 0x0EB6_0AC0;
    /// Integers of 64 bits in registers for floats. Without a condition. (NEON)
    const VADD_LONG: u32 = 0xF230_0800;
    const VSUB_LONG: u32 = 0xF330_0800;
    const VAND: u32 = 0xF200_0110;
    const VORR: u32 = 0xF220_0110;
    const VEOR: u32 = 0xF300_0110;
    /// Counts the ones of each byte, and adds neighbours up to numbers of twice
    /// their size, which goes to bit 18 (NEON).
    const VCNT: u32 = 0xF3B0_0500;
    const VPADDL: u32 = 0xF3B0_0280;
}

/// When an instruction acts, by the flags of a comparison.
struct Condition;

impl Condition {
    const EQ: u32 = 0;
    const NE: u32 = 1;
    /// Higher or the same, and lower, without a sign. `HS` is also greater or equal
    /// of floats, and true with a NaN.
    const HS: u32 = 2;
    const LO: u32 = 3;
    /// Less, also of floats: false with a NaN.
    const MI: u32 = 4;
    /// A NaN was compared.
    const VS: u32 = 6;
    /// Higher, and lower or the same, without a sign. `LS` is also less or equal
    /// of floats: false with a NaN.
    const HI: u32 = 8;
    const LS: u32 = 9;
    const GE: u32 = 10;
    const LT: u32 = 11;
    /// Greater, also of floats: false with a NaN.
    const GT: u32 = 12;
    const LE: u32 = 13;
    const ALWAYS: u32 = 14;
}

/// What a processor has beyond ARMv7-A with VFPv3 and 16 registers for floats.
#[derive(Clone, Copy, Debug)]
struct Features {
    /// Divisions of integers.
    divides: bool,
    neon: bool,
    /// The instructions of ARMv8 for floats.
    rounds: bool,
}

impl Features {
    /// What the processor has, or `None` if it lacks what the machine needs.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn detect() -> Option<Self> {
        use std::ffi::c_ulong;
        unsafe extern "C" {
            fn getauxval(kind: c_ulong) -> c_ulong;
        }
        const HWCAP: c_ulong = 16;
        const HWCAP2: c_ulong = 26;
        const NEON: c_ulong = 1 << 12;
        // (With 32 or with 16 registers. Only processors with ARMv7 have it.)
        const VFPV3: c_ulong = 1 << 13 | 1 << 14;
        const IDIVA: c_ulong = 1 << 17;
        // (Only processors with ARMv8 have it, and nearly all of them.)
        const CRC32: c_ulong = 1 << 4;
        // SAFETY: the function only reads what the system told the program when it
        // started.
        let (first, second) = unsafe { (getauxval(HWCAP), getauxval(HWCAP2)) };
        let features = Self { divides: first & IDIVA != 0, neon: first & NEON != 0, rounds: second & CRC32 != 0 };
        (cfg!(target_endian = "little") && first & VFPV3 != 0).then_some(features)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn detect() -> Option<Self> {
        None
    }

    fn get() -> Option<Self> {
        static FEATURES: OnceLock<Option<Features>> = OnceLock::new();
        *FEATURES.get_or_init(Self::detect)
    }
}

/// A jump whose distance is written when the code is complete.
#[derive(Clone, Copy, Debug)]
struct Jump {
    /// The number of the instruction.
    at: usize,
    to: Label,
}

/// Writes code for the instruction set A32 of ARMv7-A with VFPv3, for the calling
/// conventions of AAPCS with floats in registers for floats or not: the functions
/// here are called with integers only.
///
/// A register for floats is one of 64 bits; an `f32` is in its low half. They hold
/// integers of 64 bits too, whose halves are brought into registers for integers
/// where NEON is missing or has no instruction. NEON never computes with floats: it
/// takes subnormal numbers for zero.
///
/// `r0` to `r3`, `d0` and `d1` hold what a single step needs for itself and nothing
/// between steps. The frame is, from the stack pointer up: the four inputs, the
/// address of the arguments, the two numbers of a [`Helper`], the registers that
/// one may change, the slots, the arrays.
#[derive(Debug)]
pub(super) struct AArch32 {
    code: Vec<u32>,
    /// The number of the instruction that each label stands before.
    labels: Vec<Option<usize>>,
    jumps: Vec<Jump>,
    features: Features,
    /// The size of the frame.
    bytes: u32,
    /// Where the first slot is, in bytes from the stack pointer.
    slots: u32,
    /// Where each array is, in bytes from the stack pointer.
    arrays: Vec<u32>,
    /// The registers for integers that are saved, as bits.
    saved: u32,
    /// The registers for floats that are saved.
    saved_floats: Vec<Register>,
    /// The registers that hold values and that a helper may change.
    changed: Vec<Register>,
}

impl AArch32 {
    /// For integers that a step needs for itself.
    const FIRST: Register = Register(0);
    const SECOND: Register = Register(1);
    const THIRD: Register = Register(2);
    const FOURTH: Register = Register(3);
    /// A register that holds values, for the one step that needs five: it keeps
    /// what was there on the stack meanwhile.
    const FIFTH: Register = Register(4);
    /// For floats that a step needs for itself.
    const FLOAT: Register = Register(0);
    const OTHER: Register = Register(1);
    const STACK: Register = Register(13);
    const LINK: Register = Register(14);
    const PROGRAM: Register = Register(15);

    /// Where the address of the arguments is in the frame, above the inputs, then
    /// where `FIFTH` is kept, the numbers of a helper, and what it may change.
    const ARGUMENTS: u32 = 16;
    const KEPT: u32 = 20;
    const LEFT: u32 = 24;
    const RIGHT: u32 = 32;
    const CHANGED: u32 = 40;
    /// The stack is touched at least every so many bytes: the smallest page.
    const PAGE: u32 = 4096;

    /// An instruction that always acts.
    fn emit(&mut self, word: u32) {
        self.when(Condition::ALWAYS, word);
    }

    /// An instruction under a condition.
    fn when(&mut self, condition: u32, word: u32) {
        self.code.push(condition << 28 | word);
    }

    /// An operation of two registers.
    const fn three(op: u32, to: Register, a: Register, b: Register) -> u32 {
        op | (a.0 as u32) << 16 | (to.0 as u32) << 12 | b.0 as u32
    }

    /// An operation of one register.
    const fn two(op: u32, to: Register, a: Register) -> u32 {
        Self::three(op, to, Register(0), a)
    }

    /// An operation of a register and a number below 256.
    const fn number(op: u32, to: Register, a: Register, number: u32) -> u32 {
        op | Opcode::NUMBER | (a.0 as u32) << 16 | (to.0 as u32) << 12 | number
    }

    /// A shift by a number, which is not zero for shifts to the right.
    const fn shift(way: u32, to: Register, a: Register, distance: u32) -> u32 {
        Self::two(Opcode::MOV | way | distance << 7, to, a)
    }

    /// A shift by the low byte of a register: from 32 on nothing is left.
    const fn shift_by(way: u32, to: Register, a: Register, distance: Register) -> u32 {
        Self::two(Opcode::MOV | way | Opcode::BY_REGISTER | (distance.0 as u32) << 8, to, a)
    }

    const fn is_double(scalar: Scalar) -> bool {
        scalar.bytes() == 8
    }

    const fn is_wide(scalar: Scalar) -> bool {
        !scalar.is_float() && scalar.bytes() == 8
    }

    /// Where the three registers of an instruction for floats go: those of 32 bits
    /// are the low halves, whose numbers are twice as large, and have their lowest
    /// bit in a place of its own (which is zero then).
    const fn float(double: bool, op: u32, to: Register, a: Register, b: Register) -> u32 {
        let double = if double { Opcode::DOUBLE } else { 0 };
        // (A number of 32 bits is `2n`: its upper four bits are `n`.)
        op | double | (a.0 as u32) << 16 | (to.0 as u32) << 12 | b.0 as u32
    }

    /// An instruction for one float.
    fn float_two(&mut self, scalar: Scalar, op: u32, to: Register, a: Register) {
        self.emit(op | Self::float(Self::is_double(scalar), 0, to, Register(0), a));
    }

    /// Compares two floats, and brings the flags to the conditions.
    fn compare_floats(&mut self, scalar: Scalar, a: Register, b: Register) {
        self.float_two(scalar, Opcode::VCMP, a, b);
        self.emit(Opcode::VMRS);
    }

    /// The halves of an integer of 64 bits, in registers for integers.
    fn halves(&mut self, low: Register, high: Register, from: Register) {
        self.emit(Opcode::VMOV_TO_INTEGERS | Self::three(0, low, high, from));
    }

    fn join(&mut self, to: Register, low: Register, high: Register) {
        self.emit(Opcode::VMOV_FROM_INTEGERS | Self::three(0, low, high, to));
    }

    /// The low 32 bits of a register for floats, and back.
    fn low(&mut self, to: Register, from: Register) {
        self.emit(Opcode::VMOV_TO_INTEGER | (from.0 as u32) << 16 | (to.0 as u32) << 12);
    }

    fn lift(&mut self, to: Register, from: Register) {
        self.emit(Opcode::VMOV_FROM_INTEGER | (to.0 as u32) << 16 | (from.0 as u32) << 12);
    }

    /// The bits of an integer that is smaller than the registers compute with.
    const fn narrow(scalar: Scalar) -> Option<u32> {
        match scalar.bits() {
            bits @ (8 | 16) => Some(bits),
            _ => None,
        }
    }

    /// The low bits of an integer with zeros above.
    fn cut(&mut self, scalar: Scalar, to: Register, from: Register) {
        match Self::narrow(scalar) {
            Some(8) => self.emit(Self::two(Opcode::UXTB, to, from)),
            Some(_) => self.emit(Self::two(Opcode::UXTH, to, from)),
            None => self.copy(Scalar::U32, to, from),
        }
    }

    /// Cuts what a computation left above the bits of a small integer.
    fn wrap(&mut self, scalar: Scalar, register: Register) {
        if Self::narrow(scalar).is_some() {
            self.cut(scalar, register, register);
        }
    }

    /// A register with the value as an integer of 32 bits with its sign: `to` for
    /// small integers with a sign, else `a` itself.
    fn signed(&mut self, scalar: Scalar, to: Register, a: Register) -> Register {
        match Self::narrow(scalar) {
            Some(bits) if scalar.is_signed() => {
                self.emit(Self::two(if bits == 8 { Opcode::SXTB } else { Opcode::SXTH }, to, a));
                to
            }
            _ => a,
        }
    }

    /// Any number in a register for integers.
    fn immediate(&mut self, to: Register, value: u32) {
        if !value < 256 {
            return self.emit(Self::number(Opcode::MVN, to, Register(0), !value));
        }
        let half = |half: u32| (half & 0xf000) << 4 | (to.0 as u32) << 12 | half & 0xfff;
        self.emit(Opcode::MOVW | half(value & 0xffff));
        if value >> 16 != 0 {
            self.emit(Opcode::MOVT | half(value >> 16));
        }
    }

    /// `from + value`, where `from` is not `to` if the number needs it. Sums wrap.
    fn add(&mut self, to: Register, from: Register, value: u32) {
        match value {
            0 if to == from => {}
            0..256 => self.emit(Self::number(Opcode::ADD, to, from, value)),
            _ if value.wrapping_neg() < 256 => self.emit(Self::number(Opcode::SUB, to, from, value.wrapping_neg())),
            _ => {
                let other = if to == from { Self::FOURTH } else { to };
                self.immediate(other, value);
                self.emit(Self::three(Opcode::ADD, to, from, other));
            }
        }
    }

    /// Compares two integers of at most 32 bits.
    fn compare(&mut self, scalar: Scalar, a: Register, b: Register) {
        let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::SECOND, b));
        self.emit(Self::three(Opcode::CMP, Register(0), a, b));
    }

    /// Compares two integers of 64 bits whose halves are in the first four
    /// registers: gives the condition under which the first is less, and the one
    /// under which it is not. Takes `to`.
    fn compare_halves(&mut self, scalar: Scalar, to: Register) -> (u32, u32) {
        self.emit(Self::three(Opcode::CMP, Register(0), Self::FIRST, Self::THIRD));
        self.emit(Self::three(Opcode::SBCS, to, Self::SECOND, Self::FOURTH));
        if scalar.is_signed() { (Condition::LT, Condition::GE) } else { (Condition::LO, Condition::HS) }
    }

    /// The condition under which a comparison of the integers `a` and `b` says that
    /// `op` holds, or for `Min` and `Max` that `a` comes out.
    const fn condition(op: BinaryOp, scalar: Scalar) -> u32 {
        match (op, scalar.is_float(), scalar.is_signed()) {
            (BinaryOp::Eq, ..) => Condition::EQ,
            (BinaryOp::Ne, ..) => Condition::NE,
            (BinaryOp::Lt, true, _) => Condition::MI,
            (BinaryOp::Le, true, _) => Condition::LS,
            (BinaryOp::Le, false, true) => Condition::LE,
            (BinaryOp::Le, false, false) => Condition::LS,
            (BinaryOp::Max, _, true) => Condition::GT,
            (BinaryOp::Max, _, false) => Condition::HI,
            (_, _, true) => Condition::LT,
            (_, _, false) => Condition::LO,
        }
    }

    /// One if a condition holds, else zero.
    fn set(&mut self, condition: u32, to: Register) {
        self.emit(Self::number(Opcode::MOV, to, Register(0), 0));
        self.when(condition, Self::number(Opcode::MOV, to, Register(0), 1));
    }

    /// The bits of a jump to an instruction, which count from the second one after
    /// the jump.
    fn distance(from: usize, to: usize) -> Option<u32> {
        let distance = to as i64 - from as i64 - 2;
        (-(1i64 << 23)..1 << 23).contains(&distance).then_some(distance as u32 & 0x00ff_ffff)
    }

    /// A jump back to an instruction that is near, under a condition.
    fn back(&mut self, condition: u32, to: usize) {
        let distance = Self::distance(self.code.len(), to).unwrap_or(0);
        self.when(condition, Opcode::B | distance);
    }

    fn jump_if(&mut self, condition: u32, to: Label) {
        self.jumps.push(Jump { at: self.code.len(), to });
        self.when(condition, Opcode::B);
    }

    /// A load or store of a scalar at a base plus a number. Takes `THIRD` and
    /// `FOURTH`, which are not `register`.
    fn transfer(&mut self, scalar: Scalar, load: bool, register: Register, base: Register, offset: u32) {
        let op = if load { Opcode::LOAD } else { 0 };
        let float = scalar.is_float() || Self::is_wide(scalar);
        let most = match scalar.bytes() {
            _ if float => 1024,
            2 => 256,
            _ => 4096,
        };
        // (Floats are at multiples of 4.)
        if offset >= most || (float && !offset.is_multiple_of(4)) {
            self.add(Self::THIRD, base, offset);
            return self.transfer(scalar, load, register, Self::THIRD, 0);
        }
        let registers = Self::three(0, register, base, Register(0));
        self.emit(match scalar.bytes() {
            _ if float => Self::float(Self::is_double(scalar), Opcode::VSTR | Opcode::UP | op, register, base, Register(0)) | (offset / 4),
            1 => Opcode::STR | Opcode::BYTE | op | registers | offset,
            2 => Opcode::STRH | op | registers | (offset & 0xf0) << 4 | offset & 0xf,
            _ => Opcode::STR | op | registers | offset,
        });
    }

    /// The same at a base plus a register, which is shifted.
    fn transfer_indexed(&mut self, scalar: Scalar, load: bool, register: Register, base: Register, index: Register, shift: u32) {
        let op = if load { Opcode::LOAD } else { 0 };
        let float = scalar.is_float() || Self::is_wide(scalar);
        if float || (scalar.bytes() == 2 && shift != 0) {
            self.emit(Self::three(Opcode::ADD | shift << 7, Self::THIRD, base, index));
            return self.transfer(scalar, load, register, Self::THIRD, 0);
        }
        let op = match scalar.bytes() {
            1 => Opcode::STR_INDEXED | Opcode::BYTE | shift << 7 | op,
            2 => Opcode::STRH_INDEXED | op,
            _ => Opcode::STR_INDEXED | shift << 7 | op,
        };
        self.emit(Self::three(op, register, base, index));
    }

    /// A load or store of a scalar of a buffer.
    fn access(&mut self, scalar: Scalar, load: bool, register: Register, place: Place) {
        // (Addresses have 32 bits: sums and products wrap to the same one.)
        let offset = place.offset as u32;
        if offset == 0 && place.stride.is_power_of_two() {
            return self.transfer_indexed(scalar, load, register, place.base, place.index, place.stride.trailing_zeros());
        }
        self.element(Self::FIRST, place);
        self.transfer(scalar, load, register, Self::FIRST, offset);
    }

    /// The address of the element of a place.
    fn element(&mut self, to: Register, place: Place) {
        if place.stride.is_power_of_two() {
            return self.emit(Self::three(Opcode::ADD | place.stride.trailing_zeros() << 7, to, place.base, place.index));
        }
        self.immediate(Self::FOURTH, place.stride);
        self.emit(Self::product(Opcode::MLA, to, place.index, Self::FOURTH, place.base));
    }

    /// A product of `a` and `b`, with `c` or the low half of the product at bit 12.
    const fn product(op: u32, to: Register, a: Register, b: Register, c: Register) -> u32 {
        op | (to.0 as u32) << 16 | (c.0 as u32) << 12 | (b.0 as u32) << 8 | a.0 as u32
    }

    /// Calls a function with the two numbers of the frame.
    fn call(&mut self, helper: Helper) {
        for (number, register) in self.changed.clone().into_iter().enumerate() {
            self.transfer(Scalar::F64, false, register, Self::STACK, Self::CHANGED + 8 * number as u32);
        }
        self.add(Self::FIRST, Self::STACK, Self::LEFT);
        // (Addresses have 32 bits where this machine runs. The lowest one tells
        // whether the function is of the other instruction set.)
        self.immediate(Self::FOURTH, helper.address() as u32);
        self.emit(Opcode::BLX | Self::FOURTH.0 as u32);
        for (number, register) in self.changed.clone().into_iter().enumerate() {
            self.transfer(Scalar::F64, true, register, Self::STACK, Self::CHANGED + 8 * number as u32);
        }
    }

    /// Makes room for the frame, saves registers, and fills what is fixed.
    fn enter(&mut self, arrays: u32, array_bytes: u32) {
        self.emit(Opcode::PUSH | self.saved);
        let pushed = 4 * self.saved.count_ones() + 8 * self.saved_floats.len() as u32;
        if let (Some(first), count) = (self.saved_floats.first().copied(), self.saved_floats.len() as u32) {
            // (They follow each other; the instruction counts words.)
            self.emit(Opcode::VPUSH | (first.0 as u32) << 12 | (2 * count));
        }
        // The last input is on the stack.
        self.transfer(Scalar::U32, true, Register(12), Self::STACK, pushed);

        // The stack grows by pages that the system notices when they are touched
        // in order, and ends with a page that stops what goes too far.
        let (pages, rest) = (self.bytes / Self::PAGE, self.bytes % Self::PAGE);
        // (4096 is 1, turned to the right by 20 bits.)
        let page = 1 | 10 << 8;
        if pages > 0 {
            self.immediate(Self::LINK, pages);
            let top = self.code.len();
            self.emit(Self::number(Opcode::SUB, Self::STACK, Self::STACK, page));
            self.transfer(Scalar::U32, false, Self::LINK, Self::STACK, 0);
            self.emit(Self::number(Opcode::SUBS, Self::LINK, Self::LINK, 1));
            self.back(Condition::NE, top);
        }
        if rest > 0 {
            self.immediate(Self::LINK, rest);
            self.emit(Self::three(Opcode::SUB, Self::STACK, Self::STACK, Self::LINK));
        }
        for (number, input) in [1, 2, 3, 12].into_iter().enumerate() {
            self.transfer(Scalar::U32, false, Register(input), Self::STACK, 4 * number as u32);
        }
        self.transfer(Scalar::U32, false, Register(0), Self::STACK, Self::ARGUMENTS);
        if array_bytes > 0 {
            // Arrays start as zeros, as the interpreter has them.
            self.add(Self::FIRST, Self::STACK, arrays);
            self.immediate(Self::SECOND, array_bytes / 8);
            self.immediate(Self::THIRD, 0);
            self.join(Self::FLOAT, Self::THIRD, Self::THIRD);
            let top = self.code.len();
            self.transfer(Scalar::F64, false, Self::FLOAT, Self::FIRST, 0);
            self.emit(Self::number(Opcode::ADD, Self::FIRST, Self::FIRST, 8));
            self.emit(Self::number(Opcode::SUBS, Self::SECOND, Self::SECOND, 1));
            self.back(Condition::NE, top);
        }
    }

    fn binary_float(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let double = Self::is_double(scalar);
        let op = match op {
            BinaryOp::Add => Opcode::VADD,
            BinaryOp::Sub => Opcode::VSUB,
            BinaryOp::Mul => Opcode::VMUL,
            BinaryOp::Div => Opcode::VDIV,
            BinaryOp::Min | BinaryOp::Max => {
                // `b` if it is less (or more) than `a`, or if `a` is a NaN.
                let replace = Self::float(double, Opcode::VMOV, to, Register(0), b);
                self.copy(scalar, to, a);
                self.compare_floats(scalar, b, a);
                self.when(if op == BinaryOp::Min { Condition::MI } else { Condition::GT }, replace);
                self.compare_floats(scalar, a, a);
                return self.when(Condition::VS, replace);
            }
            _ => {
                self.compare_floats(scalar, a, b);
                return self.set(Self::condition(op, scalar), to);
            }
        };
        self.emit(Self::float(double, op, to, a, b));
    }

    /// Rounds a float to an integer without the instructions of ARMv8.
    fn round(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        let double = Self::is_double(scalar);
        // From here on every float is an integer. Adding this number to one that is
        // smaller leaves no room for digits after the point: the sum is rounded to
        // the nearest integer, and to the even one of two.
        let limit = if double { 2f64.powi(52).to_bits() } else { 2f32.powi(23).to_bits() as u64 };
        let (limits, size) = (Self::FLOAT, Self::OTHER);
        self.constant(scalar, limits, limit);
        self.float_two(scalar, Opcode::VABS, size, a);
        self.copy(scalar, to, a);
        self.compare_floats(scalar, size, limits);
        // (Also for a NaN.)
        let whole = self.code.len();
        self.when(Condition::ALWAYS, 0);
        self.emit(Self::float(double, Opcode::VADD, to, size, limits));
        self.emit(Self::float(double, Opcode::VSUB, to, to, limits));
        // Now with the sign of `a`, which the nearest integer may have lost: one
        // step to the side that was asked for, if it lies on the other.
        self.sign(scalar, to, a);
        if op != UnaryOp::RoundEven {
            self.constant(scalar, limits, if double { 1f64.to_bits() } else { 1f32.to_bits() as u64 });
            if op == UnaryOp::Trunc {
                // Of the sizes, the one of `to` may be larger.
                self.float_two(scalar, Opcode::VABS, to, to);
                self.compare_floats(scalar, to, size);
            } else {
                self.compare_floats(scalar, to, a);
            }
            let (beyond, step) = if op == UnaryOp::Ceil { (Condition::MI, Opcode::VADD) } else { (Condition::GT, Opcode::VSUB) };
            self.when(beyond, Self::float(double, step, to, to, limits));
            self.sign(scalar, to, a);
        }
        let end = self.code.len();
        self.code[whole] = Condition::HS << 28 | Opcode::B | Self::distance(whole, end).unwrap_or(0);
    }

    /// Gives `to` the sign of `a`.
    fn sign(&mut self, scalar: Scalar, to: Register, a: Register) {
        let high = |register: Register| if scalar.bytes() == 8 { 1 << 21 | 1 << 8 | (register.0 as u32) << 16 } else { (register.0 as u32) << 16 };
        // (The high half has the sign; `f32` is the low half alone.)
        self.emit(Opcode::VMOV_TO_INTEGER | high(a) | (Self::FIRST.0 as u32) << 12);
        self.float_two(scalar, Opcode::VABS, to, to);
        self.emit(Self::number(Opcode::CMP, Register(0), Self::FIRST, 0));
        self.when(Condition::MI, Self::float(Self::is_double(scalar), Opcode::VNEG, to, Register(0), to));
    }

    fn unary_wide(&mut self, op: UnaryOp, to: Register, a: Register) {
        let (first, second, third) = (Self::FIRST, Self::SECOND, Self::THIRD);
        if op == UnaryOp::CountOnes && self.features.neon {
            return self.count_ones(to, a, 3);
        }
        if op == UnaryOp::CountOnes {
            self.transfer(Scalar::U64, false, a, Self::STACK, Self::LEFT);
            self.call(Helper::unary(op, Scalar::U64));
            return self.transfer(Scalar::U64, true, to, Self::STACK, Self::LEFT);
        }
        self.halves(first, second, a);
        match op {
            UnaryOp::Neg => {
                self.emit(Opcode::RSBS_NUMBER | Self::three(0, first, first, Register(0)));
                self.emit(Opcode::RSC_NUMBER | Self::three(0, second, second, Register(0)));
            }
            UnaryOp::Not => {
                self.emit(Self::two(Opcode::MVN, first, first));
                self.emit(Self::two(Opcode::MVN, second, second));
            }
            UnaryOp::Abs => {
                // All bits are turned if the number is below zero, and one is
                // added.
                self.emit(Self::shift(Opcode::ASR, third, second, 31));
                self.emit(Self::three(Opcode::EOR, first, first, third));
                self.emit(Self::three(Opcode::EOR, second, second, third));
                self.emit(Self::three(Opcode::SUBS, first, first, third));
                self.emit(Self::three(Opcode::SBC, second, second, third));
            }
            _ => {
                // The zeros of one half, and those of the other if it has no one.
                let (near, far) = if op == UnaryOp::LeadingZeros { (second, first) } else { (first, second) };
                if op == UnaryOp::TrailingZeros {
                    self.emit(Self::two(Opcode::RBIT, first, first));
                    self.emit(Self::two(Opcode::RBIT, second, second));
                }
                self.emit(Self::two(Opcode::CLZ, third, near));
                self.emit(Self::number(Opcode::CMP, Register(0), near, 0));
                self.when(Condition::EQ, Self::two(Opcode::CLZ, third, far));
                self.when(Condition::EQ, Self::number(Opcode::ADD, third, third, 32));
                self.emit(Self::two(Opcode::MOV, first, third));
                self.immediate(second, 0);
            }
        }
        self.join(to, first, second);
    }

    /// Counts ones with NEON. The sums grow `times` times to twice their size, from
    /// bytes on.
    fn count_ones(&mut self, to: Register, a: Register, times: u32) {
        self.code.push(Self::two(Opcode::VCNT, to, a));
        for size in 0..times {
            self.code.push(Self::two(Opcode::VPADDL | size << 18, to, to));
        }
    }

    fn binary_wide(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let (first, second, third, fourth) = (Self::FIRST, Self::SECOND, Self::THIRD, Self::FOURTH);
        let whole = match op {
            BinaryOp::Add => Opcode::VADD_LONG,
            BinaryOp::Sub => Opcode::VSUB_LONG,
            BinaryOp::And => Opcode::VAND,
            BinaryOp::Or => Opcode::VORR,
            BinaryOp::Xor => Opcode::VEOR,
            _ => 0,
        };
        if whole != 0 && self.features.neon {
            return self.code.push(Self::three(whole, to, a, b));
        }
        if matches!(op, BinaryOp::Div | BinaryOp::Rem) {
            self.transfer(scalar, false, a, Self::STACK, Self::LEFT);
            self.transfer(scalar, false, b, Self::STACK, Self::RIGHT);
            self.call(Helper::binary(op, scalar));
            return self.transfer(scalar, true, to, Self::STACK, Self::LEFT);
        }
        // `a <= b` is not `b < a`.
        let (a, b) = if op == BinaryOp::Le { (b, a) } else { (a, b) };
        self.halves(first, second, a);
        self.halves(third, fourth, b);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let (low, high) = match op {
                    BinaryOp::Add => (Opcode::ADDS, Opcode::ADC),
                    BinaryOp::Sub => (Opcode::SUBS, Opcode::SBC),
                    BinaryOp::And => (Opcode::AND, Opcode::AND),
                    BinaryOp::Or => (Opcode::ORR, Opcode::ORR),
                    _ => (Opcode::EOR, Opcode::EOR),
                };
                self.emit(Self::three(low, first, first, third));
                self.emit(Self::three(high, second, second, fourth));
            }
            BinaryOp::Mul => {
                // The product of the low halves, and above it the products of each
                // low half with the other high one.
                self.emit(Self::product(Opcode::MUL, second, second, third, Register(0)));
                self.emit(Self::product(Opcode::MLA, second, first, fourth, second));
                self.emit(Self::product(Opcode::UMULL, fourth, first, third, first));
                self.emit(Self::three(Opcode::ADD, second, second, fourth));
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                // What leaves the one half enters the other: shifted by what is
                // missing to 32, or by what is beyond. Of both distances one is
                // negative, whose low byte shifts everything out.
                self.emit(Self::number(Opcode::AND, third, third, 63));
                let arithmetic = op == BinaryOp::Shr && scalar.is_signed();
                let (way, back, near, far) = match op {
                    BinaryOp::Shl => (Opcode::LSL, Opcode::LSR, second, first),
                    _ => (if arithmetic { Opcode::ASR } else { Opcode::LSR }, Opcode::LSL, first, second),
                };
                let inner = if op == BinaryOp::Shl { Opcode::LSL } else { Opcode::LSR };
                self.emit(Self::shift_by(inner, near, near, third));
                self.emit(Opcode::RSB_NUMBER | Self::three(0, fourth, third, Register(0)) | 32);
                self.emit(Self::three(Opcode::ORR | back | Opcode::BY_REGISTER | (fourth.0 as u32) << 8, near, near, far));
                self.emit(Self::number(Opcode::SUBS, fourth, third, 32));
                // (A shift that repeats the sign never leaves zeros: it only counts
                // from 32 on.)
                let beyond = Self::three(Opcode::ORR | way | Opcode::BY_REGISTER | (fourth.0 as u32) << 8, near, near, far);
                let replaced = Self::shift_by(way, near, far, fourth);
                match arithmetic {
                    true => self.when(Condition::GE, replaced),
                    false => self.emit(beyond),
                }
                self.emit(Self::shift_by(way, far, far, third));
            }
            BinaryOp::Min | BinaryOp::Max => {
                let double = |from| Self::float(true, Opcode::VMOV, to, Register(0), from);
                let (less, not) = self.compare_halves(scalar, Self::FIRST);
                self.emit(double(a));
                // (`a` stays if it is the lesser one, or if it is not.)
                self.when(if op == BinaryOp::Min { not } else { less }, double(b));
                return;
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                self.emit(Self::three(Opcode::EOR, first, first, third));
                self.emit(Self::three(Opcode::EOR, second, second, fourth));
                self.emit(Self::three(Opcode::ORRS, first, first, second));
                return self.set(Self::condition(op, scalar), to);
            }
            _ => {
                let (less, not) = self.compare_halves(scalar, Self::FIRST);
                return self.set(if op == BinaryOp::Lt { less } else { not }, to);
            }
        }
        self.join(to, first, second);
    }
}

impl Machine for AArch32 {
    // A function saves all of them.
    const INTEGERS: &'static [Register] = &[Register(4), Register(5), Register(6), Register(7), Register(8), Register(9)];
    // It saves those from 8 on.
    const FLOATS: &'static [Register] =
        &[Register(5), Register(6), Register(7), Register(8), Register(9), Register(10), Register(11), Register(12), Register(13), Register(14), Register(15)];
    const INTEGER_SCRATCH: [Register; 4] = [Register(10), Register(11), Register(12), Register(14)];
    const FLOAT_SCRATCH: [Register; 3] = [Register(2), Register(3), Register(4)];
    const WIDES: Wides = Wides::Floats;
    const ADDRESS: Scalar = Scalar::U32;

    fn supported() -> Result<()> {
        match Features::get() {
            Some(_) => Ok(()),
            None => Err(Error::Unavailable("machine code needs Linux on a processor with ARMv7-A and VFPv3".to_owned())),
        }
    }

    fn new(frame: &Frame, _far: bool) -> Self {
        // (`supported` was asked before.)
        let features = Features::get().unwrap_or(Features { divides: false, neon: false, rounds: false });
        let saved = frame.integers.iter().fold(1 << 10 | 1 << 11 | 1 << Self::LINK.0, |saved, register| saved | 1u32 << register.0);
        // An instruction saves registers that follow each other.
        let last = frame.floats.iter().map(|register| register.0).max().unwrap_or(0);
        let saved_floats: Vec<Register> = (8..=last).map(Register).collect();
        let changed: Vec<Register> = frame.floats.iter().filter(|register| register.0 < 8).copied().collect();
        let slots = Self::CHANGED + 8 * changed.len() as u32;
        let first = slots + 8 * frame.slots;
        let arrays = frame.arrays.iter().map(|start| first + start).collect();
        // The stack pointer is at a multiple of 8 when a function starts, and when
        // it calls one.
        let bytes = first + frame.array_bytes + 4 * (saved.count_ones() % 2);
        let (code, labels, jumps) = (Vec::new(), Vec::new(), Vec::new());
        let mut machine = Self { code, labels, jumps, features, bytes, slots, arrays, saved, saved_floats, changed };
        machine.enter(first, frame.array_bytes);
        machine
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        self.immediate(Self::FIRST, self.bytes);
        self.emit(Self::three(Opcode::ADD, Self::STACK, Self::STACK, Self::FIRST));
        if let (Some(first), count) = (self.saved_floats.first().copied(), self.saved_floats.len() as u32) {
            self.emit(Opcode::VPOP | (first.0 as u32) << 12 | (2 * count));
        }
        // What was the address to return to is where the program goes on.
        self.emit(Opcode::POP | self.saved & !(1 << Self::LINK.0) | 1 << Self::PROGRAM.0);

        for jump in &self.jumps {
            self.code[jump.at] |= Self::distance(jump.at, (*self.labels.get(jump.to.0 as usize)?)?)?;
        }
        Some(self.code.iter().flat_map(|word| word.to_le_bytes()).collect())
    }

    fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    fn bind(&mut self, label: Label) {
        self.labels[label.0 as usize] = Some(self.code.len());
    }

    fn jump(&mut self, to: Label) {
        self.jump_if(Condition::ALWAYS, to);
    }

    fn jump_unless(&mut self, condition: Register, to: Label) {
        self.emit(Self::number(Opcode::CMP, Register(0), condition, 0));
        self.jump_if(Condition::EQ, to);
    }

    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label) {
        let less = match Self::is_wide(scalar) {
            true => {
                self.halves(Self::FIRST, Self::SECOND, counter);
                self.halves(Self::THIRD, Self::FOURTH, end);
                self.compare_halves(scalar, Self::FIRST).0
            }
            false => {
                self.compare(scalar, counter, end);
                Self::condition(BinaryOp::Lt, scalar)
            }
        };
        self.jump_if(less, to);
    }

    fn increment(&mut self, scalar: Scalar, counter: Register) {
        if Self::is_wide(scalar) {
            self.halves(Self::FIRST, Self::SECOND, counter);
            self.emit(Self::number(Opcode::ADDS, Self::FIRST, Self::FIRST, 1));
            self.emit(Self::number(Opcode::ADC, Self::SECOND, Self::SECOND, 0));
            return self.join(counter, Self::FIRST, Self::SECOND);
        }
        self.emit(Self::number(Opcode::ADD, counter, counter, 1));
        self.wrap(scalar, counter);
    }

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64) {
        if !scalar.is_float() && !Self::is_wide(scalar) {
            return self.immediate(to, bits as u32);
        }
        let (low, high) = (bits as u32, (bits >> 32) as u32);
        self.immediate(Self::FIRST, low);
        if scalar.bytes() == 4 {
            return self.lift(to, Self::FIRST);
        }
        if low == high {
            return self.join(to, Self::FIRST, Self::FIRST);
        }
        self.immediate(Self::SECOND, high);
        self.join(to, Self::FIRST, Self::SECOND);
    }

    fn copy(&mut self, scalar: Scalar, to: Register, from: Register) {
        match scalar.is_float() || Self::is_wide(scalar) {
            _ if to == from => {}
            true => self.float_two(scalar, Opcode::VMOV, to, from),
            false => self.emit(Self::two(Opcode::MOV, to, from)),
        }
    }

    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register) {
        let scalar = if scalar.bytes() < 4 { Scalar::U32 } else { scalar };
        self.transfer(scalar, false, from, Self::STACK, self.slots + 8 * slot);
    }

    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32) {
        // (Small integers have zeros above, in slots too.)
        let scalar = if scalar.bytes() < 4 { Scalar::U32 } else { scalar };
        self.transfer(scalar, true, to, Self::STACK, self.slots + 8 * slot);
    }

    fn argument(&mut self, scalar: Scalar, to: Register, slot: u32, shift: u32) {
        self.transfer(Scalar::U32, true, Self::FIRST, Self::STACK, Self::ARGUMENTS);
        let offset = 8 * slot + shift / 8;
        match scalar {
            Scalar::Bool => {
                self.transfer(Scalar::U32, true, to, Self::FIRST, offset);
                self.emit(Self::number(Opcode::AND, to, to, 1));
            }
            // (The low end of a slot comes first.)
            _ => self.transfer(scalar, true, to, Self::FIRST, offset),
        }
    }

    fn input(&mut self, to: Register, input: u32) {
        self.transfer(Scalar::U32, true, to, Self::STACK, 4 * input);
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        if Self::is_wide(scalar) {
            return self.unary_wide(op, to, a);
        }
        if scalar.is_float() {
            let registers = Self::float(Self::is_double(scalar), 0, to, Register(0), a);
            return match op {
                UnaryOp::Neg => self.emit(Opcode::VNEG | registers),
                UnaryOp::Abs => self.emit(Opcode::VABS | registers),
                UnaryOp::Sqrt => self.emit(Opcode::VSQRT | registers),
                _ if !self.features.rounds => self.round(op, scalar, to, a),
                UnaryOp::Floor => self.code.push(Opcode::VRINTM | registers),
                UnaryOp::Ceil => self.code.push(Opcode::VRINTP | registers),
                UnaryOp::Trunc => self.emit(Opcode::VRINTZ | registers),
                _ => self.code.push(Opcode::VRINTN | registers),
            };
        }
        match op {
            UnaryOp::Neg => self.emit(Opcode::RSB_NUMBER | Self::three(0, to, a, Register(0))),
            UnaryOp::Not if scalar == Scalar::Bool => self.emit(Self::number(Opcode::EOR, to, a, 1)),
            UnaryOp::Not => self.emit(Self::two(Opcode::MVN, to, a)),
            UnaryOp::Abs => {
                let a = self.signed(scalar, Self::FIRST, a);
                self.emit(Self::number(Opcode::CMP, Register(0), a, 0));
                self.emit(Self::two(Opcode::MOV, to, a));
                self.when(Condition::MI, Opcode::RSB_NUMBER | Self::three(0, to, a, Register(0)));
            }
            UnaryOp::CountOnes if self.features.neon => {
                self.lift(Self::FLOAT, a);
                self.count_ones(Self::FLOAT, Self::FLOAT, 2);
                self.low(to, Self::FLOAT);
            }
            UnaryOp::CountOnes => {
                self.transfer(Scalar::U32, false, a, Self::STACK, Self::LEFT);
                self.call(Helper::unary(op, Scalar::U32));
                self.transfer(Scalar::U32, true, to, Self::STACK, Self::LEFT);
            }
            UnaryOp::LeadingZeros => {
                self.emit(Self::two(Opcode::CLZ, to, a));
                if let Some(bits) = Self::narrow(scalar) {
                    self.emit(Self::number(Opcode::SUB, to, to, u32::BITS - bits));
                }
            }
            _ => {
                // The zeros at the low end are those at the high end of the bits
                // in reverse. A one above a small integer ends the count there.
                let a = match Self::narrow(scalar) {
                    Some(bits) => {
                        // (`1 << bits`: 1, turned to the right by what is missing
                        // to 32.)
                        self.emit(Self::number(Opcode::ORR, Self::FIRST, a, 1 | ((u32::BITS - bits) / 2) << 8));
                        Self::FIRST
                    }
                    None => a,
                };
                self.emit(Self::two(Opcode::RBIT, to, a));
                self.emit(Self::two(Opcode::CLZ, to, to));
            }
        }
        if matches!(op, UnaryOp::Neg | UnaryOp::Not | UnaryOp::Abs) {
            self.wrap(scalar, to);
        }
    }

    fn binary(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        if scalar.is_float() {
            return self.binary_float(op, scalar, to, a, b);
        }
        if Self::is_wide(scalar) {
            return self.binary_wide(op, scalar, to, a, b);
        }
        match op {
            BinaryOp::Add => self.emit(Self::three(Opcode::ADD, to, a, b)),
            BinaryOp::Sub => self.emit(Self::three(Opcode::SUB, to, a, b)),
            BinaryOp::Mul => self.emit(Self::product(Opcode::MUL, to, a, b, Register(0))),
            BinaryOp::And => self.emit(Self::three(Opcode::AND, to, a, b)),
            BinaryOp::Or => self.emit(Self::three(Opcode::ORR, to, a, b)),
            BinaryOp::Xor => self.emit(Self::three(Opcode::EOR, to, a, b)),
            BinaryOp::Div | BinaryOp::Rem if self.features.divides => {
                // The processor divides by zero to zero, and the least number by
                // -1 to itself.
                let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::SECOND, b));
                let divide = if scalar.is_signed() { Opcode::SDIV } else { Opcode::UDIV };
                self.emit(divide | (to.0 as u32) << 16 | (b.0 as u32) << 8 | a.0 as u32);
                if op == BinaryOp::Rem {
                    // `a - to * b`, which would be `a` for a divisor of zero.
                    self.emit(Self::product(Opcode::MLS, to, to, b, a));
                    self.emit(Self::number(Opcode::CMP, Register(0), b, 0));
                    self.when(Condition::EQ, Self::number(Opcode::MOV, to, Register(0), 0));
                }
            }
            BinaryOp::Div | BinaryOp::Rem => {
                let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::SECOND, b));
                self.transfer(Scalar::U32, false, a, Self::STACK, Self::LEFT);
                self.transfer(Scalar::U32, false, b, Self::STACK, Self::RIGHT);
                self.call(Helper::binary(op, if scalar.is_signed() { Scalar::I32 } else { Scalar::U32 }));
                self.transfer(Scalar::U32, true, to, Self::STACK, Self::LEFT);
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                // The distance counts modulo the width.
                self.emit(Self::number(Opcode::AND, Self::FIRST, b, scalar.bits() - 1));
                let a = self.signed(scalar, Self::SECOND, a);
                let way = match (op, scalar.is_signed()) {
                    (BinaryOp::Shl, _) => Opcode::LSL,
                    (_, true) => Opcode::ASR,
                    (_, false) => Opcode::LSR,
                };
                self.emit(Self::shift_by(way, to, a, Self::FIRST));
            }
            BinaryOp::Min | BinaryOp::Max => {
                self.compare(scalar, a, b);
                self.emit(Self::two(Opcode::MOV, to, b));
                self.when(Self::condition(op, scalar), Self::two(Opcode::MOV, to, a));
            }
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le => {
                self.compare(scalar, a, b);
                self.set(Self::condition(op, scalar), to);
            }
        }
        if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem | BinaryOp::Shl | BinaryOp::Shr) {
            self.wrap(scalar, to);
        }
    }

    fn select(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register) {
        self.emit(Self::number(Opcode::CMP, Register(0), condition, 0));
        let take = |from| match scalar.is_float() || Self::is_wide(scalar) {
            true => Self::float(Self::is_double(scalar), Opcode::VMOV, to, Register(0), from),
            false => Self::two(Opcode::MOV, to, from),
        };
        self.when(Condition::NE, take(a));
        self.when(Condition::EQ, take(b));
    }

    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float()) {
            (true, true) if from != scalar => self.float_two(from, Opcode::VCVT, to, a),
            (true, true) => self.copy(scalar, to, a),
            (false, true) | (true, false) if Self::is_wide(from) || Self::is_wide(scalar) => {
                // (Of an `f32` only the low half is read.)
                self.transfer(from, false, a, Self::STACK, Self::LEFT);
                self.call(Helper::cast(from, scalar));
                self.transfer(scalar, true, to, Self::STACK, Self::LEFT);
            }
            (false, true) => {
                let a = self.signed(from, Self::FIRST, a);
                let convert = if from.is_signed() { Opcode::VCVT_FROM_SIGNED } else { Opcode::VCVT_FROM_UNSIGNED };
                self.lift(Self::FLOAT, a);
                self.float_two(scalar, convert, to, Self::FLOAT);
            }
            (true, false) => {
                // (Small integers without a sign are numbers of 32 bits with one.)
                let convert = if scalar == Scalar::U32 { Opcode::VCVT_TO_UNSIGNED } else { Opcode::VCVT_TO_SIGNED };
                self.float_two(from, convert, Self::FLOAT, a);
                self.low(to, Self::FLOAT);
                if let Some(bits) = Self::narrow(scalar) {
                    let nearest = if scalar.is_signed() { Opcode::SSAT | (bits - 1) << 16 } else { Opcode::USAT | bits << 16 };
                    self.emit(Self::two(nearest, to, to));
                    self.wrap(scalar, to);
                }
            }
            (false, false) if Self::is_wide(from) && Self::is_wide(scalar) => self.copy(scalar, to, a),
            (false, false) if Self::is_wide(from) => {
                self.low(to, a);
                self.wrap(scalar, to);
            }
            (false, false) if Self::is_wide(scalar) => {
                let a = self.signed(from, Self::FIRST, a);
                match from.is_signed() {
                    true => self.emit(Self::shift(Opcode::ASR, Self::SECOND, a, 31)),
                    false => self.immediate(Self::SECOND, 0),
                }
                self.join(to, a, Self::SECOND);
            }
            (false, false) if from.is_signed() && scalar.bits() > from.bits() => {
                let a = self.signed(from, to, a);
                self.cut(scalar, to, a);
            }
            (false, false) => self.cut(scalar, to, a),
        }
    }

    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float(), scalar.bytes()) {
            (true, false, 4) => self.low(to, a),
            (false, true, 4) => self.lift(to, a),
            // Both are in registers of one kind.
            _ => self.copy(scalar, to, a),
        }
    }

    fn load(&mut self, scalar: Scalar, to: Register, place: Place) {
        self.access(scalar, true, to, place);
    }

    fn store(&mut self, scalar: Scalar, place: Place, value: Register) {
        self.access(scalar, false, value, place);
    }

    fn address(&mut self, to: Register, place: Place) {
        self.element(to, place);
        self.add(to, to, place.offset as u32);
    }

    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register) {
        self.add(Self::FIRST, Self::STACK, self.arrays[array as usize]);
        self.transfer_indexed(scalar, true, to, Self::FIRST, index, scalar.bytes().trailing_zeros());
    }

    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register) {
        self.add(Self::FIRST, Self::STACK, self.arrays[array as usize]);
        self.transfer_indexed(scalar, false, value, Self::FIRST, index, scalar.bytes().trailing_zeros());
    }

    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register) {
        let (first, second, third, fourth, fifth) = (Self::FIRST, Self::SECOND, Self::THIRD, Self::FOURTH, Self::FIFTH);
        let registers = |op: u32, to: Register, from: Register| op | (address.0 as u32) << 16 | (to.0 as u32) << 12 | from.0 as u32;
        // The store tells whether another thread came between: then everything is
        // done again.
        if Self::is_wide(scalar) {
            self.transfer(Scalar::U32, false, fifth, Self::STACK, Self::KEPT);
            let top = self.code.len();
            self.emit(registers(Opcode::LDREX | Opcode::LONG, first, Register(0)));
            self.halves(third, fourth, value);
            let halves = match op {
                AtomicOp::Add => Some((Opcode::ADDS, Opcode::ADC)),
                AtomicOp::And => Some((Opcode::AND, Opcode::AND)),
                AtomicOp::Or => Some((Opcode::ORR, Opcode::ORR)),
                AtomicOp::Xor => Some((Opcode::EOR, Opcode::EOR)),
                AtomicOp::Min | AtomicOp::Max | AtomicOp::Exchange => None,
            };
            match halves {
                Some((low, high)) => {
                    self.emit(Self::three(low, third, first, third));
                    self.emit(Self::three(high, fourth, second, fourth));
                }
                None if op == AtomicOp::Exchange => {}
                None => {
                    let (less, not) = self.compare_halves(scalar, fifth);
                    let stays = if op == AtomicOp::Min { less } else { not };
                    self.when(stays, Self::two(Opcode::MOV, third, first));
                    self.when(stays, Self::two(Opcode::MOV, fourth, second));
                }
            }
            self.emit(registers(Opcode::STREX | Opcode::LONG, fifth, third));
            self.emit(Self::number(Opcode::CMP, Register(0), fifth, 0));
            self.back(Condition::NE, top);
            self.transfer(Scalar::U32, true, fifth, Self::STACK, Self::KEPT);
            return self.join(to, first, second);
        }
        let top = self.code.len();
        self.emit(registers(Opcode::LDREX, to, Register(0)));
        let new = match op {
            AtomicOp::Exchange => value,
            AtomicOp::Min | AtomicOp::Max => {
                let op = if op == AtomicOp::Min { BinaryOp::Min } else { BinaryOp::Max };
                self.emit(Self::three(Opcode::CMP, Register(0), to, value));
                self.emit(Self::two(Opcode::MOV, first, value));
                self.when(Self::condition(op, scalar), Self::two(Opcode::MOV, first, to));
                first
            }
            _ => {
                let op = match op {
                    AtomicOp::Add => Opcode::ADD,
                    AtomicOp::And => Opcode::AND,
                    AtomicOp::Or => Opcode::ORR,
                    _ => Opcode::EOR,
                };
                self.emit(Self::three(op, first, to, value));
                first
            }
        };
        self.emit(registers(Opcode::STREX, second, new));
        self.emit(Self::number(Opcode::CMP, Register(0), second, 0));
        self.back(Condition::NE, top);
    }

    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register) {
        let (first, second, third, fourth, fifth) = (Self::FIRST, Self::SECOND, Self::THIRD, Self::FOURTH, Self::FIFTH);
        let registers = |op: u32, to: Register, from: Register| op | (address.0 as u32) << 16 | (to.0 as u32) << 12 | from.0 as u32;
        // Another value than the expected one stays: what follows is left out.
        if Self::is_wide(scalar) {
            self.transfer(Scalar::U32, false, fifth, Self::STACK, Self::KEPT);
            let top = self.code.len();
            self.emit(registers(Opcode::LDREX | Opcode::LONG, first, Register(0)));
            self.halves(third, fourth, expected);
            self.emit(Self::three(Opcode::CMP, Register(0), first, third));
            self.when(Condition::EQ, Self::three(Opcode::CMP, Register(0), second, fourth));
            let other = self.code.len();
            self.when(Condition::NE, Opcode::B | Self::distance(other, other + 5).unwrap_or(0));
            self.halves(third, fourth, new);
            self.emit(registers(Opcode::STREX | Opcode::LONG, fifth, third));
            self.emit(Self::number(Opcode::CMP, Register(0), fifth, 0));
            self.back(Condition::NE, top);
            self.transfer(Scalar::U32, true, fifth, Self::STACK, Self::KEPT);
            return self.join(to, first, second);
        }
        let top = self.code.len();
        self.emit(registers(Opcode::LDREX, to, Register(0)));
        self.emit(Self::three(Opcode::CMP, Register(0), to, expected));
        self.when(Condition::EQ, registers(Opcode::STREX, second, new));
        self.when(Condition::EQ, Self::number(Opcode::CMP, Register(0), second, 1));
        self.back(Condition::EQ, top);
    }
}
