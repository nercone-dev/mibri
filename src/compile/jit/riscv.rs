use super::helper::Helper;
use super::{Frame, Label, Machine, Place, Register, Wides};
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, BinaryOp, Scalar, UnaryOp};
use std::sync::OnceLock;

/// The fixed bits of the instructions that [`RISCV`] writes. Registers and numbers
/// are put into them.
struct Opcode;

impl Opcode {
    /// Makes an operation of integers work on 32 bits where registers have 64.
    const WORD: u32 = 1 << 3;

    /// Operations of two registers.
    const ADD: u32 = 0x0000_0033;
    const SUB: u32 = 0x4000_0033;
    const SLL: u32 = 0x0000_1033;
    /// One if the first is less, else zero: with a sign, and without one.
    const SLT: u32 = 0x0000_2033;
    const SLTU: u32 = 0x0000_3033;
    const XOR: u32 = 0x0000_4033;
    const SRL: u32 = 0x0000_5033;
    const SRA: u32 = 0x4000_5033;
    const OR: u32 = 0x0000_6033;
    const AND: u32 = 0x0000_7033;
    const MUL: u32 = 0x0200_0033;
    /// The high half of a product without a sign.
    const MULHU: u32 = 0x0200_3033;
    const DIV: u32 = 0x0200_4033;
    const DIVU: u32 = 0x0200_5033;
    const REM: u32 = 0x0200_6033;
    const REMU: u32 = 0x0200_7033;
    /// Operations of a register and a number of 12 bits with a sign.
    const ADDI: u32 = 0x0000_0013;
    const SLLI: u32 = 0x0000_1013;
    const SLTIU: u32 = 0x0000_3013;
    const XORI: u32 = 0x0000_4013;
    const SRLI: u32 = 0x0000_5013;
    const SRAI: u32 = 0x4000_5013;
    const ANDI: u32 = 0x0000_7013;
    /// A number of 20 bits above 12 zeros, and the same added to the address of the
    /// instruction.
    const LUI: u32 = 0x0000_0037;
    const AUIPC: u32 = 0x0000_0017;

    /// Jumps: with the distance in the instruction, and to an address in a register
    /// plus a number. Both write where they came from to a register.
    const JAL: u32 = 0x0000_006F;
    const JALR: u32 = 0x0000_0067;
    /// Jumps if two registers are so. The opposite is the one with bit 12 turned.
    const BEQ: u32 = 0x0000_0063;
    const BNE: u32 = 0x0000_1063;
    const BLT: u32 = 0x0000_4063;
    const BLTU: u32 = 0x0000_6063;
    const OPPOSITE: u32 = 1 << 12;

    /// Loads and stores of integers and of floats. The size goes to bit 12, and
    /// `UNSIGNED` leaves zeros above the integer that is loaded.
    const LOAD: u32 = 0x0000_0003;
    const STORE: u32 = 0x0000_0023;
    const LOAD_FLOAT: u32 = 0x0000_0007;
    const STORE_FLOAT: u32 = 0x0000_0027;
    const UNSIGNED: u32 = 4 << 12;

    /// Changes of memory in one step, which give the old value. Of 32 bits; `LONG`
    /// makes them 64.
    const AMOADD: u32 = 0x0000_202F;
    const AMOSWAP: u32 = 0x0800_202F;
    /// A load that watches the address, and a store that only happens if nothing
    /// else wrote there since.
    const LR: u32 = 0x1000_202F;
    const SC: u32 = 0x1800_202F;
    const AMOXOR: u32 = 0x2000_202F;
    const AMOOR: u32 = 0x4000_202F;
    const AMOAND: u32 = 0x6000_202F;
    const AMOMIN: u32 = 0x8000_202F;
    const AMOMAX: u32 = 0xA000_202F;
    const AMOMINU: u32 = 0xC000_202F;
    const AMOMAXU: u32 = 0xE000_202F;
    const LONG: u32 = 1 << 12;

    /// Shifts a register to the left by 1, 2 or 3, which goes to bit 13, and adds
    /// another one. (Zba)
    const SHADD: u32 = 0x2000_0033;
    /// The same of the low 32 bits without a sign, also by 0. (Zba)
    const ADD_UW: u32 = 0x0800_003B;
    const SHADD_UW: u32 = 0x2000_003B;
    /// Of 32 and 64 bits, by [`Opcode::WORD`]. (Zbb)
    const CLZ: u32 = 0x6000_1013;
    const CTZ: u32 = 0x6010_1013;
    const CPOP: u32 = 0x6020_1013;
    const SEXT_B: u32 = 0x6040_1013;
    const SEXT_H: u32 = 0x6050_1013;
    const MIN: u32 = 0x0A00_4033;
    const MINU: u32 = 0x0A00_5033;
    const MAX: u32 = 0x0A00_6033;
    const MAXU: u32 = 0x0A00_7033;

    /// Makes an instruction for floats work on `f64` instead of `f32`.
    const DOUBLE: u32 = 1 << 25;
    const FADD: u32 = 0x0000_0053;
    const FSUB: u32 = 0x0800_0053;
    const FMUL: u32 = 0x1000_0053;
    const FDIV: u32 = 0x1800_0053;
    const FSQRT: u32 = 0x5800_0053;
    /// The first float with the sign of the second, with the opposite of it, and
    /// with the product of both signs.
    const FSGNJ: u32 = 0x2000_0053;
    const FSGNJN: u32 = 0x2000_1053;
    const FSGNJX: u32 = 0x2000_2053;
    /// One if the comparison holds, else zero: also with a NaN.
    const FLE: u32 = 0xA000_0053;
    const FLT: u32 = 0xA000_1053;
    const FEQ: u32 = 0xA000_2053;
    const FCVT_TO_SINGLE: u32 = 0x4010_0053;
    const FCVT_TO_DOUBLE: u32 = 0x4200_0053;
    /// To and from integers. The size and the sign go to bit 20: `UNSIGNED_WORD`,
    /// `LONG_WORD`.
    const FCVT_TO_INTEGER: u32 = 0xC000_0053;
    const FCVT_FROM_INTEGER: u32 = 0xD000_0053;
    const UNSIGNED_WORD: u32 = 1 << 20;
    const LONG_WORD: u32 = 2 << 20;
    /// The bits of a float as an integer, and back.
    const FMV_TO_INTEGER: u32 = 0xE000_0053;
    const FMV_FROM_INTEGER: u32 = 0xF000_0053;
    /// How results are rounded: to zero, down, and up. Without one of them it is to
    /// the nearest, and to the even one of two.
    const TO_ZERO: u32 = 1 << 12;
    const DOWN: u32 = 2 << 12;
    const UP: u32 = 3 << 12;
}

/// What a processor has beyond the instructions of every one with Linux: those for
/// integers, products, atomic operations and floats (IMAFD).
#[derive(Clone, Copy, Debug)]
struct Features {
    /// Addresses of elements (Zba).
    addresses: bool,
    /// Counting bits, the lesser one of two integers, and signs (Zbb).
    bits: bool,
}

impl Features {
    const NONE: Self = Self { addresses: false, bits: false };

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn detect() -> Self {
        use std::ffi::c_long;
        /// A question to the system, and its answer.
        #[repr(C)]
        struct Probe {
            key: i64,
            value: u64,
        }
        unsafe extern "C" {
            fn syscall(number: c_long, ...) -> c_long;
        }
        const PROBE: c_long = 258;
        const EXTENSIONS: i64 = 4;
        let mut probe = Probe { key: EXTENSIONS, value: 0 };
        let (pointer, none) = (&raw mut probe, 0 as c_long);
        // SAFETY: the call takes one question, asks about every processor, and
        // writes nothing but the answer. Systems that do not know it refuse.
        let refused = unsafe { syscall(PROBE, pointer, 1 as c_long, none, none, none) } != 0;
        // (A question that the system does not know gets the key -1.)
        match refused || probe.key != EXTENSIONS {
            true => Self::NONE,
            false => Self { addresses: probe.value & 1 << 3 != 0, bits: probe.value & 1 << 4 != 0 },
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn detect() -> Self {
        Self::NONE
    }

    fn get() -> Self {
        static FEATURES: OnceLock<Features> = OnceLock::new();
        *FEATURES.get_or_init(Self::detect)
    }
}

/// How a jump is written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reach {
    /// One instruction with a condition: 4 kibibytes.
    Near,
    /// One instruction without one: a mebibyte.
    Middle,
    /// Two instructions: everything.
    Far,
}

/// A jump whose distance is written when the code is complete.
#[derive(Clone, Copy, Debug)]
struct Jump {
    /// The number of the instruction.
    at: usize,
    to: Label,
    reach: Reach,
}

/// Writes code for RISC-V with the extensions M, A, F and D, for the calling
/// convention of C. `WIDE` says whether registers for integers have 64 bits.
///
/// A register holds an integer as the number that it is, with its sign, in all of
/// its bits. Only a `u32` in 64 bits is held as the `i32` with the same bits: the
/// instructions for 32 bits give that, and comparisons come out the same. Where
/// registers have 32 bits, integers of 64 bits are in pairs of them.
///
/// `x1` keeps the address of the arguments (the address to return to is on the
/// stack). `x5`, `x6`, `x7`, `x28`, `f0` and `f1` hold what a single step needs for
/// itself and nothing between steps. The frame is, from the stack pointer up: the
/// four inputs, the address of the arguments, the two numbers of a [`Helper`], the
/// registers that are saved, those that a helper may change, the slots, the arrays.
#[derive(Debug)]
pub(super) struct RISCV<const WIDE: bool> {
    code: Vec<u32>,
    /// The number of the instruction that each label stands before.
    labels: Vec<Option<usize>>,
    jumps: Vec<Jump>,
    far: bool,
    features: Features,
    /// The size of the frame.
    bytes: u32,
    /// Where the first slot is, in bytes from the stack pointer.
    slots: u32,
    /// Where each array is, in bytes from the stack pointer.
    arrays: Vec<u32>,
    /// The registers that are saved, whether each is one for floats, and where it is
    /// in the frame.
    saved: Vec<(Register, bool, u32)>,
    /// The same of those that hold values and that a helper may change.
    changed: Vec<(Register, bool, u32)>,
}

impl<const WIDE: bool> RISCV<WIDE> {
    const ZERO: Register = Register(0);
    const ARGUMENTS: Register = Register(1);
    const STACK: Register = Register(2);
    /// For integers that a step needs for itself. `PLACE` is for addresses, and for
    /// numbers that an instruction has no room for.
    const FIRST: Register = Register(5);
    const SECOND: Register = Register(6);
    const THIRD: Register = Register(7);
    const PLACE: Register = Register(28);
    /// For floats that a step needs for itself.
    const FLOAT: Register = Register(0);
    const OTHER: Register = Register(1);

    /// Where the address of the arguments is in the frame, above the inputs, and
    /// then the numbers of a helper.
    const KEPT: u32 = 16;
    const LEFT: u32 = 24;
    const RIGHT: u32 = 32;
    const SAVED: u32 = 40;
    /// The stack is touched at least every so many bytes: the smallest page.
    const PAGE: u32 = 4096;

    /// An integer that is as large as a register.
    const WHOLE: Scalar = if WIDE { Scalar::U64 } else { Scalar::U32 };
    const BITS: u32 = Self::WHOLE.bits();

    fn emit(&mut self, word: u32) {
        self.code.push(word);
    }

    fn three(&mut self, op: u32, to: Register, a: Register, b: Register) {
        self.emit(op | (b.0 as u32) << 20 | (a.0 as u32) << 15 | (to.0 as u32) << 7);
    }

    fn two(&mut self, op: u32, to: Register, a: Register) {
        self.three(op, to, a, Register(0));
    }

    /// An operation with a number from -2048 to 2047.
    fn number(&mut self, op: u32, to: Register, a: Register, number: i32) {
        debug_assert!((-2048..2048).contains(&number));
        self.two(op | (number as u32) << 20, to, a);
    }

    /// The high register of a pair.
    const fn high(low: Register) -> Register {
        Register(low.0 + 1)
    }

    const fn is_wide(scalar: Scalar) -> bool {
        !scalar.is_float() && scalar.bytes() == 8
    }

    /// Whether a type is in a pair of registers.
    const fn is_pair(scalar: Scalar) -> bool {
        !WIDE && Self::is_wide(scalar)
    }

    const fn double(scalar: Scalar) -> u32 {
        if matches!(scalar, Scalar::F64) { Opcode::DOUBLE } else { 0 }
    }

    /// What makes an operation one of the size of a type: of 32 bits for smaller
    /// ones too.
    const fn word(scalar: Scalar) -> u32 {
        if WIDE && scalar.bytes() < 8 { Opcode::WORD } else { 0 }
    }

    /// Brings a register to the form in which it holds an integer of a type, from
    /// the low bits of a register.
    fn form(&mut self, scalar: Scalar, to: Register, from: Register) {
        let above = Self::BITS.wrapping_sub(scalar.bits()) as i32;
        match scalar {
            Scalar::U8 => self.number(Opcode::ANDI, to, from, 0xff),
            Scalar::I8 if self.features.bits => self.two(Opcode::SEXT_B, to, from),
            Scalar::I16 if self.features.bits => self.two(Opcode::SEXT_H, to, from),
            Scalar::I8 | Scalar::I16 => {
                self.number(Opcode::SLLI, to, from, above);
                self.number(Opcode::SRAI, to, to, above);
            }
            Scalar::U16 => {
                self.number(Opcode::SLLI, to, from, above);
                self.number(Opcode::SRLI, to, to, above);
            }
            Scalar::U32 | Scalar::I32 if WIDE => self.number(Opcode::ADDI | Opcode::WORD, to, from, 0),
            _ => self.move_integer(to, from),
        }
    }

    /// Cuts what a computation left above the bits of a small integer.
    fn wrap(&mut self, scalar: Scalar, register: Register) {
        if matches!(scalar.bits(), 8 | 16) {
            self.form(scalar, register, register);
        }
    }

    fn move_integer(&mut self, to: Register, from: Register) {
        if to != from {
            self.number(Opcode::ADDI, to, from, 0);
        }
    }

    /// Any number in a register for integers: with its sign, if registers are
    /// larger.
    fn immediate(&mut self, to: Register, value: i64) {
        if let Ok(number) = i32::try_from(value) {
            // (The low part has a sign: the high part makes up for it.)
            let low = number << 20 >> 20;
            let high = number.wrapping_sub(low) as u32;
            let from = match high {
                0 => Self::ZERO,
                _ => {
                    self.emit(Opcode::LUI | high | (to.0 as u32) << 7);
                    to
                }
            };
            if low != 0 || high == 0 {
                let word = if WIDE && high != 0 { Opcode::WORD } else { 0 };
                self.number(Opcode::ADDI | word, to, from, low);
            }
            return;
        }
        // The low 12 bits are added to the rest, which is made in the same way
        // without the zeros at its end.
        let low = value << 52 >> 52;
        let rest = value.wrapping_sub(low);
        let zeros = rest.trailing_zeros();
        self.immediate(to, rest >> zeros);
        self.number(Opcode::SLLI, to, to, zeros as i32);
        if low != 0 {
            self.number(Opcode::ADDI, to, to, low as i32);
        }
    }

    /// `from + value`, a sum that wraps. Takes `PLACE` if `to` is `from`, or `THIRD`
    /// if both are `PLACE`.
    fn add(&mut self, to: Register, from: Register, value: i64) {
        match i32::try_from(value) {
            Ok(number @ -2048..2048) => match number {
                0 => self.move_integer(to, from),
                _ => self.number(Opcode::ADDI, to, from, number),
            },
            _ => {
                let other = match to == from {
                    true if to == Self::PLACE => Self::THIRD,
                    true => Self::PLACE,
                    false => to,
                };
                self.immediate(other, if WIDE { value } else { value as i32 as i64 });
                self.three(Opcode::ADD, to, from, other);
            }
        }
    }

    /// A jump over the next `instructions` instructions under a condition.
    fn skip(&mut self, op: u32, a: Register, b: Register, instructions: u32) {
        let distance = Self::branch(4 * (instructions as i32 + 1));
        self.three(op | distance, Self::ZERO, a, b);
    }

    /// A jump back to an instruction that is near, under a condition.
    fn back(&mut self, op: u32, a: Register, b: Register, to: usize) {
        let distance = Self::branch(4 * (to as i32 - self.code.len() as i32));
        self.three(op | distance, Self::ZERO, a, b);
    }

    /// The bits of a distance in a jump with a condition, and in one without.
    const fn branch(distance: i32) -> u32 {
        let distance = distance as u32;
        (distance >> 12 & 1) << 31 | (distance >> 5 & 0x3f) << 25 | (distance >> 1 & 0xf) << 8 | (distance >> 11 & 1) << 7
    }

    const fn leap(distance: i32) -> u32 {
        let distance = distance as u32;
        (distance >> 20 & 1) << 31 | (distance >> 1 & 0x3ff) << 21 | (distance >> 11 & 1) << 20 | (distance >> 12 & 0xff) << 12
    }

    /// Whether a label stands so near before this point that a jump of some bits
    /// reaches it. Where labels that come later will stand, is not known.
    fn is_near(&self, to: Label, bits: u32) -> bool {
        self.labels[to.0 as usize].is_some_and(|at| 4 * (self.code.len() - at) <= 1 << bits)
    }

    fn jump_if(&mut self, op: u32, a: Register, b: Register, to: Label) {
        if self.far && !self.is_near(to, 12) {
            // The jump under the opposite condition skips one that reaches further,
            // which takes one instruction or two.
            let at = self.code.len();
            self.three(op ^ Opcode::OPPOSITE, Self::ZERO, a, b);
            self.jump(to);
            self.code[at] |= Self::branch(4 * (self.code.len() - at) as i32);
            return;
        }
        self.jumps.push(Jump { at: self.code.len(), to, reach: Reach::Near });
        self.three(op, Self::ZERO, a, b);
    }

    /// Loads or stores a scalar at a base plus a number. Takes `PLACE` and `THIRD`.
    fn transfer(&mut self, scalar: Scalar, load: bool, register: Register, base: Register, offset: i64) {
        // (A pair needs room for both of its halves.)
        if !(-2048..2040).contains(&offset) {
            self.add(Self::PLACE, base, offset);
            return self.transfer(scalar, load, register, Self::PLACE, 0);
        }
        let offset = offset as i32;
        if Self::is_pair(scalar) {
            self.transfer(Scalar::U32, load, register, base, offset as i64);
            return self.transfer(Scalar::U32, load, Self::high(register), base, offset as i64 + 4);
        }
        let size = scalar.bytes().trailing_zeros() << 12;
        // (A `u32` is held as an `i32`.)
        let unsigned = if matches!(scalar, Scalar::Bool | Scalar::U8 | Scalar::U16) { Opcode::UNSIGNED } else { 0 };
        match (load, scalar.is_float()) {
            (true, true) => self.number(Opcode::LOAD_FLOAT | size, register, base, offset),
            (true, false) => self.number(Opcode::LOAD | size | unsigned, register, base, offset),
            (false, float) => {
                let op = if float { Opcode::STORE_FLOAT } else { Opcode::STORE };
                let (low, high) = (offset as u32 & 0x1f, offset as u32 >> 5 & 0x7f);
                self.three(op | size | high << 25 | low << 7, Self::ZERO, base, register);
            }
        }
    }

    /// Loads or stores a whole register, of either kind, in the frame.
    fn keep(&mut self, load: bool, (register, float, offset): (Register, bool, u32)) {
        self.transfer(if float { Scalar::F64 } else { Self::WHOLE }, load, register, Self::STACK, offset as i64);
    }

    /// `base + index * stride`, where the index is a `u32`.
    fn element(&mut self, to: Register, base: Register, index: Register, stride: u32) {
        let shift = stride.trailing_zeros();
        if stride.is_power_of_two() && self.features.addresses && shift <= 3 {
            return match (WIDE, shift) {
                (true, 0) => self.three(Opcode::ADD_UW, to, index, base),
                (true, _) => self.three(Opcode::SHADD_UW | shift << 13, to, index, base),
                (false, 0) => self.three(Opcode::ADD, to, index, base),
                (false, _) => self.three(Opcode::SHADD | shift << 13, to, index, base),
            };
        }
        let mut offset = index;
        if WIDE {
            // Zeros come above the index, and where it is shifted to.
            let power = if stride.is_power_of_two() { shift } else { 0 };
            self.number(Opcode::SLLI, Self::PLACE, index, 32);
            self.number(Opcode::SRLI, Self::PLACE, Self::PLACE, 32 - power as i32);
            offset = Self::PLACE;
        } else if stride.is_power_of_two() && shift > 0 {
            self.number(Opcode::SLLI, Self::PLACE, index, shift as i32);
            offset = Self::PLACE;
        }
        if !stride.is_power_of_two() {
            self.immediate(Self::THIRD, if WIDE { stride as i64 } else { stride as i32 as i64 });
            self.three(Opcode::MUL, Self::PLACE, offset, Self::THIRD);
            offset = Self::PLACE;
        }
        self.three(Opcode::ADD, to, offset, base);
    }

    /// Calls a function with the two numbers of the frame.
    fn call(&mut self, helper: Helper) {
        for register in self.changed.clone() {
            self.keep(false, register);
        }
        self.add(Register(10), Self::STACK, Self::LEFT as i64);
        // (Not through `x5`: processors take that for a return as well, and then
        // foresee the next one wrongly.)
        self.immediate(Self::THIRD, if WIDE { helper.address() as i64 } else { helper.address() as i32 as i64 });
        self.number(Opcode::JALR, Register(1), Self::THIRD, 0);
        self.keep(true, (Self::ARGUMENTS, false, Self::KEPT));
        for register in self.changed.clone() {
            self.keep(true, register);
        }
    }

    /// An operation of one operand with a helper, whose types have 32 or 64 bits.
    fn help(&mut self, helper: Helper, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        self.transfer(from, false, a, Self::STACK, Self::LEFT as i64);
        self.call(helper);
        self.transfer(scalar, true, to, Self::STACK, Self::LEFT as i64);
    }

    /// Makes room for the frame, saves registers, and fills what is fixed.
    fn enter(&mut self, arrays: u32, array_bytes: u32) {
        // The stack grows by pages that the system notices when they are touched
        // in order, and ends with a page that stops what goes too far.
        let (pages, rest) = (self.bytes / Self::PAGE, self.bytes % Self::PAGE);
        if pages > 0 {
            self.immediate(Self::FIRST, pages as i64);
            self.immediate(Self::SECOND, Self::PAGE as i64);
            let top = self.code.len();
            self.three(Opcode::SUB, Self::STACK, Self::STACK, Self::SECOND);
            self.transfer(Scalar::U32, false, Self::ZERO, Self::STACK, 0);
            self.number(Opcode::ADDI, Self::FIRST, Self::FIRST, -1);
            self.back(Opcode::BNE, Self::FIRST, Self::ZERO, top);
        }
        self.add(Self::STACK, Self::STACK, -(rest as i64));
        for register in self.saved.clone() {
            self.keep(false, register);
        }
        // The arguments arrive in `x10`, and the inputs in the next four.
        for input in 0..4 {
            self.transfer(Scalar::U32, false, Register(11 + input), Self::STACK, 4 * input as i64);
        }
        self.move_integer(Self::ARGUMENTS, Register(10));
        self.keep(false, (Self::ARGUMENTS, false, Self::KEPT));
        if array_bytes > 0 {
            // Arrays start as zeros, as the interpreter has them.
            self.add(Self::FIRST, Self::STACK, arrays as i64);
            self.add(Self::SECOND, Self::FIRST, array_bytes as i64);
            let (top, whole) = (self.code.len(), Self::WHOLE.bytes());
            self.transfer(Self::WHOLE, false, Self::ZERO, Self::FIRST, 0);
            self.number(Opcode::ADDI, Self::FIRST, Self::FIRST, whole as i32);
            self.back(Opcode::BNE, Self::FIRST, Self::SECOND, top);
        }
    }

    /// Moves a float as it is, of either size.
    fn move_float(&mut self, to: Register, from: Register) {
        if to != from {
            self.three(Opcode::FSGNJ | Opcode::DOUBLE, to, from, from);
        }
    }

    fn binary_float(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let double = Self::double(scalar);
        match op {
            BinaryOp::Add => self.three(Opcode::FADD | double, to, a, b),
            BinaryOp::Sub => self.three(Opcode::FSUB | double, to, a, b),
            BinaryOp::Mul => self.three(Opcode::FMUL | double, to, a, b),
            BinaryOp::Div => self.three(Opcode::FDIV | double, to, a, b),
            BinaryOp::Min | BinaryOp::Max => {
                // `b` if it is less (or more) than `a`, or if `a` is a NaN.
                let (less, more) = if op == BinaryOp::Min { (b, a) } else { (a, b) };
                self.move_float(to, a);
                self.three(Opcode::FLT | double, Self::FIRST, less, more);
                self.skip(Opcode::BNE, Self::FIRST, Self::ZERO, 2);
                self.three(Opcode::FEQ | double, Self::FIRST, a, a);
                self.skip(Opcode::BNE, Self::FIRST, Self::ZERO, 1);
                self.move_float(to, b);
            }
            BinaryOp::Lt => self.three(Opcode::FLT | double, to, a, b),
            BinaryOp::Le => self.three(Opcode::FLE | double, to, a, b),
            _ => {
                self.three(Opcode::FEQ | double, to, a, b);
                if op == BinaryOp::Ne {
                    self.number(Opcode::XORI, to, to, 1);
                }
            }
        }
    }

    fn round(&mut self, way: u32, scalar: Scalar, to: Register, a: Register) {
        let double = Self::double(scalar);
        // From here on every float is an integer. Adding this number, with the sign
        // of `a`, to a smaller one leaves no room for digits after the point: the
        // sum is rounded, in the way that the instruction says.
        let limit = if scalar == Scalar::F64 { 2f64.powi(52).to_bits() } else { 2f32.powi(23).to_bits() as u64 };
        self.constant(scalar, Self::FLOAT, limit);
        self.three(Opcode::FSGNJX | double, Self::OTHER, a, a);
        self.move_float(to, a);
        self.three(Opcode::FLT | double, Self::FIRST, Self::OTHER, Self::FLOAT);
        // (A NaN is not less, either.)
        self.skip(Opcode::BEQ, Self::FIRST, Self::ZERO, 4);
        self.three(Opcode::FSGNJ | double, Self::FLOAT, Self::FLOAT, a);
        self.three(Opcode::FADD | double | way, to, a, Self::FLOAT);
        self.three(Opcode::FSUB | double, to, to, Self::FLOAT);
        // (A zero may have lost its sign.)
        self.three(Opcode::FSGNJ | double, to, to, a);
    }

    /// An operation of two pairs whose result is a pair, or a `bool`.
    fn binary_pair(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let (to_high, a_high, b_high) = (Self::high(to), Self::high(a), Self::high(b));
        let (first, second) = (Self::FIRST, Self::SECOND);
        match op {
            BinaryOp::Add => {
                self.three(Opcode::ADD, to, a, b);
                self.three(Opcode::SLTU, first, to, a);
                self.three(Opcode::ADD, to_high, a_high, b_high);
                self.three(Opcode::ADD, to_high, to_high, first);
            }
            BinaryOp::Sub => {
                self.three(Opcode::SLTU, first, a, b);
                self.three(Opcode::SUB, to, a, b);
                self.three(Opcode::SUB, to_high, a_high, b_high);
                self.three(Opcode::SUB, to_high, to_high, first);
            }
            BinaryOp::Mul => {
                // The product of the low halves, and above it the products of each
                // low half with the other high one.
                self.three(Opcode::MULHU, to_high, a, b);
                self.three(Opcode::MUL, first, a_high, b);
                self.three(Opcode::ADD, to_high, to_high, first);
                self.three(Opcode::MUL, first, a, b_high);
                self.three(Opcode::ADD, to_high, to_high, first);
                self.three(Opcode::MUL, to, a, b);
            }
            BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let op = match op {
                    BinaryOp::And => Opcode::AND,
                    BinaryOp::Or => Opcode::OR,
                    _ => Opcode::XOR,
                };
                self.three(op, to, a, b);
                self.three(op, to_high, a_high, b_high);
            }
            BinaryOp::Div | BinaryOp::Rem => {
                self.transfer(scalar, false, a, Self::STACK, Self::LEFT as i64);
                self.transfer(scalar, false, b, Self::STACK, Self::RIGHT as i64);
                self.call(Helper::binary(op, scalar));
                self.transfer(scalar, true, to, Self::STACK, Self::LEFT as i64);
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                // Everything enters `near` last and leaves `far` first. Shifts count
                // modulo 32, so that only whether there are 32 more is asked.
                let left = op == BinaryOp::Shl;
                let arithmetic = !left && scalar.is_signed();
                let ((near, far), (from, source)) = if left { ((to_high, to), (a_high, a)) } else { ((to, to_high), (a, a_high)) };
                let way = match (left, arithmetic) {
                    (true, _) => Opcode::SLL,
                    (_, true) => Opcode::SRA,
                    (_, false) => Opcode::SRL,
                };
                self.number(Opcode::ANDI, first, b, 32);
                self.skip(Opcode::BEQ, first, Self::ZERO, 3);
                self.three(way, near, source, b);
                match arithmetic {
                    true => self.number(Opcode::SRAI, far, source, 31),
                    false => self.number(Opcode::ADDI, far, Self::ZERO, 0),
                }
                self.emit(Opcode::JAL | Self::leap(4 * 7));
                // `far` goes by one and then by what is missing to 31.
                let (one, back, inner) = if left { (Opcode::SRLI, Opcode::SRL, Opcode::SLL) } else { (Opcode::SLLI, Opcode::SLL, Opcode::SRL) };
                self.number(one, first, source, 1);
                self.number(Opcode::XORI, second, b, -1);
                self.three(back, first, first, second);
                self.three(inner, near, from, b);
                self.three(Opcode::OR, near, near, first);
                self.three(way, far, source, b);
            }
            BinaryOp::Min | BinaryOp::Max => {
                let (less, more) = if op == BinaryOp::Min { (a, b) } else { (b, a) };
                self.less(scalar, first, less, more);
                self.choose(scalar, to, first, a, b);
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                self.three(Opcode::XOR, first, a, b);
                self.three(Opcode::XOR, second, a_high, b_high);
                self.three(Opcode::OR, first, first, second);
                self.zero(op == BinaryOp::Eq, to, first);
            }
            BinaryOp::Lt => self.less(scalar, to, a, b),
            BinaryOp::Le => {
                self.less(scalar, to, b, a);
                self.number(Opcode::XORI, to, to, 1);
            }
        }
    }

    /// Whether a register is zero, or is not.
    fn zero(&mut self, is: bool, to: Register, a: Register) {
        match is {
            true => self.number(Opcode::SLTIU, to, a, 1),
            false => self.three(Opcode::SLTU, to, Self::ZERO, a),
        }
    }

    /// Whether an integer is less than another one. Takes `SECOND` and `THIRD` for
    /// pairs.
    fn less(&mut self, scalar: Scalar, to: Register, a: Register, b: Register) {
        let op = if scalar.is_signed() { Opcode::SLT } else { Opcode::SLTU };
        if !Self::is_pair(scalar) {
            return self.three(op, to, a, b);
        }
        // The low halves decide if the high ones are equal.
        let (a_high, b_high) = (Self::high(a), Self::high(b));
        self.three(op, Self::SECOND, a_high, b_high);
        self.three(Opcode::XOR, Self::THIRD, a_high, b_high);
        self.three(Opcode::SLTU, to, a, b);
        self.skip(Opcode::BEQ, Self::THIRD, Self::ZERO, 1);
        self.move_integer(to, Self::SECOND);
    }

    /// `a` if the `bool` is true, else `b`.
    ///
    /// Jumps over one or two moves cost nothing if they are foreseen, as those around
    /// checks of indices are.
    fn choose(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register) {
        if scalar.is_float() {
            self.move_float(to, a);
            self.skip(Opcode::BNE, condition, Self::ZERO, 1);
            return self.move_float(to, b);
        }
        let halves = if Self::is_pair(scalar) { 2 } else { 1 };
        for half in 0..halves {
            self.move_integer(Register(to.0 + half), Register(a.0 + half));
        }
        self.skip(Opcode::BNE, condition, Self::ZERO, halves as u32);
        for half in 0..halves {
            self.move_integer(Register(to.0 + half), Register(b.0 + half));
        }
    }

    /// The lesser one of two integers (or the greater one) in a register.
    fn extreme(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let (least, signed) = (op == BinaryOp::Min, scalar.is_signed());
        if self.features.bits {
            let op = match (least, signed) {
                (true, true) => Opcode::MIN,
                (true, false) => Opcode::MINU,
                (false, true) => Opcode::MAX,
                (false, false) => Opcode::MAXU,
            };
            return self.three(op, to, a, b);
        }
        let op = if signed { Opcode::BLT } else { Opcode::BLTU };
        let (less, more) = if least { (a, b) } else { (b, a) };
        // (`to` may be `a`.)
        self.move_integer(to, a);
        self.skip(op, less, more, 1);
        self.move_integer(to, b);
    }

    /// Counts bits with the instructions of Zbb.
    fn count(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        let count = match op {
            UnaryOp::CountOnes => Opcode::CPOP,
            UnaryOp::LeadingZeros => Opcode::CLZ,
            _ => Opcode::CTZ,
        };
        if !Self::is_pair(scalar) {
            return self.two(count | Self::word(scalar), to, a);
        }
        let high = Self::high(a);
        if op == UnaryOp::CountOnes {
            self.two(count, to, a);
            self.two(count, Self::FIRST, high);
            self.three(Opcode::ADD, to, to, Self::FIRST);
        } else {
            // The zeros of one half, and those of the other if it has no one.
            let (near, far) = if op == UnaryOp::LeadingZeros { (high, a) } else { (a, high) };
            self.two(count, to, near);
            self.skip(Opcode::BNE, near, Self::ZERO, 2);
            self.two(count, to, far);
            self.number(Opcode::ADDI, to, to, 32);
        }
        self.immediate(Self::high(to), 0);
    }

    /// Counts bits of any integer.
    fn count_any(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        let bits = scalar.bits();
        let small = bits < 32;
        let mut a = a;
        if small && op == UnaryOp::TrailingZeros {
            // A one above a small integer ends the count there.
            self.immediate(Self::FIRST, 1 << bits);
            self.three(Opcode::OR, Self::FIRST, Self::FIRST, a);
            a = Self::FIRST;
        } else if small && scalar.is_signed() {
            self.form(scalar.unsigned(), Self::FIRST, a);
            a = Self::FIRST;
        }
        match (self.features.bits, scalar.bytes()) {
            (true, _) => self.count(op, scalar, to, a),
            (false, 8) => self.help(Helper::unary(op, Scalar::U64), Scalar::U64, Scalar::U64, to, a),
            (false, _) => self.help(Helper::unary(op, Scalar::U32), Scalar::U32, Scalar::U32, to, a),
        }
        if small && op == UnaryOp::LeadingZeros {
            self.number(Opcode::ADDI, to, to, bits as i32 - 32);
        }
    }

    fn unary_pair(&mut self, op: UnaryOp, to: Register, a: Register) {
        let (to_high, a_high, first, second) = (Self::high(to), Self::high(a), Self::FIRST, Self::SECOND);
        match op {
            UnaryOp::Neg => {
                self.zero(false, first, a);
                self.three(Opcode::SUB, to, Self::ZERO, a);
                self.three(Opcode::SUB, to_high, Self::ZERO, a_high);
                self.three(Opcode::SUB, to_high, to_high, first);
            }
            UnaryOp::Not => {
                self.number(Opcode::XORI, to, a, -1);
                self.number(Opcode::XORI, to_high, a_high, -1);
            }
            _ => {
                // All bits are turned if the number is below zero, and one is added.
                self.number(Opcode::SRAI, first, a_high, 31);
                self.three(Opcode::XOR, to, a, first);
                self.three(Opcode::XOR, to_high, a_high, first);
                self.three(Opcode::SLTU, second, to, first);
                self.three(Opcode::SUB, to, to, first);
                self.three(Opcode::SUB, to_high, to_high, first);
                self.three(Opcode::SUB, to_high, to_high, second);
            }
        }
    }
}

impl<const WIDE: bool> Machine for RISCV<WIDE> {
    // First the registers that a function may change, then those that it saves.
    // (Pairs begin at even places.)
    const INTEGERS: &'static [Register] = &[
        Register(12),
        Register(13),
        Register(14),
        Register(15),
        Register(8),
        Register(9),
        Register(18),
        Register(19),
        Register(20),
        Register(21),
        Register(22),
        Register(23),
        Register(24),
        Register(25),
        Register(26),
        Register(27),
    ];
    const FLOATS: &'static [Register] = &[
        Register(5),
        Register(6),
        Register(7),
        Register(10),
        Register(11),
        Register(12),
        Register(13),
        Register(14),
        Register(15),
        Register(16),
        Register(17),
        Register(28),
        Register(29),
        Register(30),
        Register(31),
        Register(8),
        Register(9),
        Register(18),
        Register(19),
        Register(20),
        Register(21),
        Register(22),
        Register(23),
        Register(24),
        Register(25),
        Register(26),
        Register(27),
    ];
    const INTEGER_SCRATCH: [Register; 4] = [Register(29), Register(30), Register(31), Register(11)];
    const FLOAT_SCRATCH: [Register; 3] = [Register(2), Register(3), Register(4)];
    const WIDES: Wides = if WIDE { Wides::Integers } else { Wides::Pairs([Register(16), Register(30), Register(10)]) };
    const ADDRESS: Scalar = Self::WHOLE;
    const ATOMIC64: bool = WIDE;

    fn supported() -> Result<()> {
        // (Linux runs programs for processors without floats, too.)
        match cfg!(all(target_feature = "m", target_feature = "a", target_feature = "d")) {
            true => Ok(()),
            false => Err(Error::Unavailable("machine code needs a program for RISC-V with the extensions M, A, F and D".to_owned())),
        }
    }

    fn new(frame: &Frame, far: bool) -> Self {
        let mut offset = Self::SAVED;
        let mut place = |(register, float): (Register, bool)| {
            offset += 8;
            (register, float, offset - 8)
        };
        let integers = frame.integers.iter().map(|register| (*register, false));
        let floats = frame.floats.iter().map(|register| (*register, true));
        // A function saves `x8`, `x9`, and from `x18` to `x27`, and the same
        // registers for floats.
        let is_saved = |register: &(Register, bool)| matches!(register.0.0, 8 | 9 | 18..=27);
        let (saved, changed): (Vec<_>, Vec<_>) = integers.chain(floats).partition(is_saved);
        let saved = std::iter::once((Self::ARGUMENTS, false)).chain(saved).map(&mut place).collect();
        let changed = changed.into_iter().map(&mut place).collect();
        let first = (offset + 8 * frame.slots).next_multiple_of(16);
        let arrays = frame.arrays.iter().map(|start| first + start).collect();
        // (The stack pointer is always at a multiple of 16.)
        let bytes = first + frame.array_bytes;
        let (code, labels, jumps) = (Vec::new(), Vec::new(), Vec::new());
        let mut machine = Self { code, labels, jumps, far, features: Features::get(), bytes, slots: offset, arrays, saved, changed };
        machine.enter(first, frame.array_bytes);
        machine
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        for register in self.saved.clone() {
            self.keep(true, register);
        }
        self.add(Self::STACK, Self::STACK, self.bytes as i64);
        self.number(Opcode::JALR, Self::ZERO, Register(1), 0);

        for jump in &self.jumps {
            let distance = 4 * ((*self.labels.get(jump.to.0 as usize)?)? as i64 - jump.at as i64);
            let reaches = |bits: u32| (-(1i64 << bits)..1 << bits).contains(&distance);
            match jump.reach {
                Reach::Near if reaches(12) => self.code[jump.at] |= Self::branch(distance as i32),
                Reach::Middle if reaches(20) => self.code[jump.at] |= Self::leap(distance as i32),
                // The second instruction is never reached then.
                Reach::Far if reaches(20) => self.code[jump.at] = Opcode::JAL | Self::leap(distance as i32),
                Reach::Far if reaches(30) => {
                    let low = (distance as i32) << 20 >> 20;
                    let place = (Self::PLACE.0 as u32) << 7;
                    self.code[jump.at] = Opcode::AUIPC | (distance as i32 - low) as u32 | place;
                    self.code[jump.at + 1] |= (low as u32) << 20;
                }
                _ => return None,
            }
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
        let far = self.far && !self.is_near(to, 20);
        self.jumps.push(Jump { at: self.code.len(), to, reach: if far { Reach::Far } else { Reach::Middle } });
        self.emit(Opcode::JAL);
        if far {
            self.number(Opcode::JALR, Self::ZERO, Self::PLACE, 0);
        }
    }

    fn jump_unless(&mut self, condition: Register, to: Label) {
        self.jump_if(Opcode::BEQ, condition, Self::ZERO, to);
    }

    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label) {
        if Self::is_pair(scalar) {
            self.less(scalar, Self::FIRST, counter, end);
            return self.jump_if(Opcode::BNE, Self::FIRST, Self::ZERO, to);
        }
        self.jump_if(if scalar.is_signed() { Opcode::BLT } else { Opcode::BLTU }, counter, end, to);
    }

    fn increment(&mut self, scalar: Scalar, counter: Register) {
        self.number(Opcode::ADDI | Self::word(scalar), counter, counter, 1);
        if Self::is_pair(scalar) {
            self.zero(true, Self::FIRST, counter);
            let high = Self::high(counter);
            return self.three(Opcode::ADD, high, high, Self::FIRST);
        }
        self.wrap(scalar, counter);
    }

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64) {
        let (low, high) = (bits as i32 as i64, (bits >> 32) as i32 as i64);
        match scalar {
            Scalar::F32 | Scalar::F64 if bits == 0 => match (scalar, WIDE) {
                (Scalar::F64, true) => self.two(Opcode::FMV_FROM_INTEGER | Opcode::DOUBLE, to, Self::ZERO),
                // (Zero as an integer is zero as a float.)
                _ => self.two(Opcode::FCVT_FROM_INTEGER | Self::double(scalar), to, Self::ZERO),
            },
            Scalar::F32 => {
                self.immediate(Self::FIRST, low);
                self.two(Opcode::FMV_FROM_INTEGER, to, Self::FIRST);
            }
            Scalar::F64 if WIDE => {
                self.immediate(Self::FIRST, bits as i64);
                self.two(Opcode::FMV_FROM_INTEGER | Opcode::DOUBLE, to, Self::FIRST);
            }
            Scalar::F64 => {
                self.immediate(Self::FIRST, low);
                self.immediate(Self::SECOND, high);
                self.bitcast(Scalar::U64, scalar, to, Self::FIRST);
            }
            Scalar::U64 | Scalar::I64 if WIDE => self.immediate(to, bits as i64),
            Scalar::U64 | Scalar::I64 => {
                self.immediate(to, low);
                self.immediate(Self::high(to), high);
            }
            Scalar::I8 => self.immediate(to, bits as i8 as i64),
            Scalar::I16 => self.immediate(to, bits as i16 as i64),
            Scalar::U32 | Scalar::I32 => self.immediate(to, low),
            Scalar::Bool | Scalar::U8 | Scalar::U16 => self.immediate(to, bits as i64),
        }
    }

    fn copy(&mut self, scalar: Scalar, to: Register, from: Register) {
        if scalar.is_float() {
            return self.move_float(to, from);
        }
        self.move_integer(to, from);
        if Self::is_pair(scalar) {
            self.move_integer(Self::high(to), Self::high(from));
        }
    }

    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register) {
        // (Small integers as they are in the register.)
        let scalar = if scalar.bytes() < 4 { Scalar::I32 } else { scalar };
        self.transfer(scalar, false, from, Self::STACK, (self.slots + 8 * slot) as i64);
    }

    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32) {
        let scalar = if scalar.bytes() < 4 { Scalar::I32 } else { scalar };
        self.transfer(scalar, true, to, Self::STACK, (self.slots + 8 * slot) as i64);
    }

    fn argument(&mut self, scalar: Scalar, to: Register, slot: u32, shift: u32) {
        // (The low end of a slot comes first.)
        self.transfer(scalar, true, to, Self::ARGUMENTS, 8 * slot as i64 + shift as i64 / 8);
        if scalar == Scalar::Bool {
            self.number(Opcode::ANDI, to, to, 1);
        }
    }

    fn input(&mut self, to: Register, input: u32) {
        self.transfer(Scalar::U32, true, to, Self::STACK, 4 * input as i64);
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        if scalar.is_float() {
            let double = Self::double(scalar);
            return match op {
                UnaryOp::Neg => self.three(Opcode::FSGNJN | double, to, a, a),
                UnaryOp::Abs => self.three(Opcode::FSGNJX | double, to, a, a),
                UnaryOp::Sqrt => self.two(Opcode::FSQRT | double, to, a),
                UnaryOp::Floor => self.round(Opcode::DOWN, scalar, to, a),
                UnaryOp::Ceil => self.round(Opcode::UP, scalar, to, a),
                UnaryOp::Trunc => self.round(Opcode::TO_ZERO, scalar, to, a),
                _ => self.round(0, scalar, to, a),
            };
        }
        match op {
            UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros => return self.count_any(op, scalar, to, a),
            _ if Self::is_pair(scalar) => return self.unary_pair(op, to, a),
            UnaryOp::Neg => self.three(Opcode::SUB | Self::word(scalar), to, Self::ZERO, a),
            UnaryOp::Not if scalar == Scalar::Bool => self.number(Opcode::XORI, to, a, 1),
            UnaryOp::Not => self.number(Opcode::XORI, to, a, -1),
            _ => {
                self.number(Opcode::SRAI, Self::FIRST, a, Self::BITS as i32 - 1);
                self.three(Opcode::XOR, to, a, Self::FIRST);
                self.three(Opcode::SUB | Self::word(scalar), to, to, Self::FIRST);
            }
        }
        self.wrap(scalar, to);
    }

    fn binary(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        if scalar.is_float() {
            return self.binary_float(op, scalar, to, a, b);
        }
        if Self::is_pair(scalar) {
            return self.binary_pair(op, scalar, to, a, b);
        }
        let (word, signed) = (Self::word(scalar), scalar.is_signed());
        match op {
            BinaryOp::Add => self.three(Opcode::ADD | word, to, a, b),
            BinaryOp::Sub => self.three(Opcode::SUB | word, to, a, b),
            BinaryOp::Mul => self.three(Opcode::MUL | word, to, a, b),
            BinaryOp::And => return self.three(Opcode::AND, to, a, b),
            BinaryOp::Or => return self.three(Opcode::OR, to, a, b),
            BinaryOp::Xor => return self.three(Opcode::XOR, to, a, b),
            BinaryOp::Div | BinaryOp::Rem => {
                let divide = match (op, signed) {
                    (BinaryOp::Div, true) => Opcode::DIV,
                    (BinaryOp::Div, false) => Opcode::DIVU,
                    (_, true) => Opcode::REM,
                    (_, false) => Opcode::REMU,
                };
                // The processor divides the least number by -1 to itself, and gives
                // other numbers than zero for a divisor of zero: nothing stays of
                // them, and everything of others.
                self.three(divide | word, to, a, b);
                self.zero(true, Self::FIRST, b);
                self.number(Opcode::ADDI, Self::FIRST, Self::FIRST, -1);
                self.three(Opcode::AND, to, to, Self::FIRST);
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                // The distance counts modulo the width, which the processor does by
                // itself for 32 and 64 bits.
                let distance = match scalar.bits() {
                    bits @ (8 | 16) => {
                        self.number(Opcode::ANDI, Self::FIRST, b, bits as i32 - 1);
                        Self::FIRST
                    }
                    _ => b,
                };
                let shift = match (op, signed) {
                    (BinaryOp::Shl, _) => Opcode::SLL,
                    (_, true) => Opcode::SRA,
                    (_, false) => Opcode::SRL,
                };
                self.three(shift | word, to, a, distance);
            }
            BinaryOp::Min | BinaryOp::Max => return self.extreme(op, scalar, to, a, b),
            BinaryOp::Eq | BinaryOp::Ne => {
                self.three(Opcode::XOR, to, a, b);
                return self.zero(op == BinaryOp::Eq, to, to);
            }
            BinaryOp::Lt => return self.less(scalar, to, a, b),
            BinaryOp::Le => {
                self.less(scalar, to, b, a);
                return self.number(Opcode::XORI, to, to, 1);
            }
        }
        self.wrap(scalar, to);
    }

    fn select(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register) {
        self.choose(scalar, to, condition, a, b);
    }

    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float()) {
            (true, true) => match (from, scalar) {
                (Scalar::F32, Scalar::F64) => self.two(Opcode::FCVT_TO_DOUBLE, to, a),
                (Scalar::F64, Scalar::F32) => self.two(Opcode::FCVT_TO_SINGLE, to, a),
                _ => self.copy(scalar, to, a),
            },
            (false, true) | (true, false) if Self::is_pair(from) || Self::is_pair(scalar) => self.help(Helper::cast(from, scalar), from, scalar, to, a),
            (false, true) => {
                let size = if Self::is_wide(from) { Opcode::LONG_WORD } else { 0 };
                // (Small integers are numbers of 32 bits with a sign.)
                let unsigned = if matches!(from, Scalar::U32 | Scalar::U64) { Opcode::UNSIGNED_WORD } else { 0 };
                self.two(Opcode::FCVT_FROM_INTEGER | Self::double(scalar) | size | unsigned, to, a);
            }
            (true, false) => {
                let size = if Self::is_wide(scalar) { Opcode::LONG_WORD } else { 0 };
                let unsigned = if matches!(scalar, Scalar::U32 | Scalar::U64) { Opcode::UNSIGNED_WORD } else { 0 };
                let double = Self::double(from);
                // What is too large gives the largest integer, and so does a NaN:
                // nothing stays of that.
                self.two(Opcode::FCVT_TO_INTEGER | double | size | unsigned | Opcode::TO_ZERO, to, a);
                self.three(Opcode::FEQ | double, Self::FIRST, a, a);
                self.three(Opcode::SUB, Self::FIRST, Self::ZERO, Self::FIRST);
                self.three(Opcode::AND, to, to, Self::FIRST);
                if scalar.bits() < 32 {
                    let most = (scalar.mask() >> scalar.is_signed() as u32) as i64;
                    let least = if scalar.is_signed() { !most } else { 0 };
                    for (op, limit) in [(BinaryOp::Min, most), (BinaryOp::Max, least)] {
                        self.immediate(Self::FIRST, limit);
                        self.extreme(op, Scalar::I32, to, to, Self::FIRST);
                    }
                }
            }
            (false, false) if Self::is_pair(scalar) => match Self::is_pair(from) {
                true => self.copy(scalar, to, a),
                false => {
                    self.move_integer(to, a);
                    match from.is_signed() {
                        true => self.number(Opcode::SRAI, Self::high(to), a, 31),
                        false => self.immediate(Self::high(to), 0),
                    }
                }
            },
            // (Where registers have 64 bits, a `u32` loses the sign that it is held
            // with.)
            (false, false) if Self::is_wide(scalar) && from == Scalar::U32 => {
                if self.features.addresses {
                    return self.three(Opcode::ADD_UW, to, a, Self::ZERO);
                }
                self.number(Opcode::SLLI, to, a, 32);
                self.number(Opcode::SRLI, to, to, 32);
            }
            (false, false) => match scalar.bits() > from.bits() && !from.is_signed() {
                true => self.move_integer(to, a),
                false => self.form(scalar, to, a),
            },
        }
    }

    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        let double = if scalar.bytes() == 8 { Opcode::DOUBLE } else { 0 };
        match (from.is_float(), scalar.is_float()) {
            (true, false) | (false, true) if double != 0 && !WIDE => {
                // No instruction moves two registers.
                self.transfer(from, false, a, Self::STACK, Self::LEFT as i64);
                self.transfer(scalar, true, to, Self::STACK, Self::LEFT as i64);
            }
            (true, false) => self.two(Opcode::FMV_TO_INTEGER | double, to, a),
            (false, true) => self.two(Opcode::FMV_FROM_INTEGER | double, to, a),
            (false, false) if scalar.bytes() < 4 => self.form(scalar, to, a),
            _ => self.copy(scalar, to, a),
        }
    }

    fn load(&mut self, scalar: Scalar, to: Register, place: Place) {
        self.element(Self::PLACE, place.base, place.index, place.stride);
        self.transfer(scalar, true, to, Self::PLACE, place.offset);
    }

    fn store(&mut self, scalar: Scalar, place: Place, value: Register) {
        self.element(Self::PLACE, place.base, place.index, place.stride);
        self.transfer(scalar, false, value, Self::PLACE, place.offset);
    }

    fn address(&mut self, to: Register, place: Place) {
        self.element(to, place.base, place.index, place.stride);
        self.add(to, to, place.offset);
    }

    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register) {
        self.element(Self::PLACE, Self::STACK, index, scalar.bytes());
        self.transfer(scalar, true, to, Self::PLACE, self.arrays[array as usize] as i64);
    }

    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register) {
        self.element(Self::PLACE, Self::STACK, index, scalar.bytes());
        self.transfer(scalar, false, value, Self::PLACE, self.arrays[array as usize] as i64);
    }

    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register) {
        let op = match (op, scalar.is_signed()) {
            (AtomicOp::Add, _) => Opcode::AMOADD,
            (AtomicOp::And, _) => Opcode::AMOAND,
            (AtomicOp::Or, _) => Opcode::AMOOR,
            (AtomicOp::Xor, _) => Opcode::AMOXOR,
            (AtomicOp::Exchange, _) => Opcode::AMOSWAP,
            (AtomicOp::Min, true) => Opcode::AMOMIN,
            (AtomicOp::Min, false) => Opcode::AMOMINU,
            (AtomicOp::Max, true) => Opcode::AMOMAX,
            (AtomicOp::Max, false) => Opcode::AMOMAXU,
        };
        let long = if scalar.bytes() == 8 { Opcode::LONG } else { 0 };
        self.three(op | long, to, address, value);
    }

    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register) {
        let long = if scalar.bytes() == 8 { Opcode::LONG } else { 0 };
        let top = self.code.len();
        self.two(Opcode::LR | long, to, address);
        // Another value stays: the store and the jump back are skipped.
        self.skip(Opcode::BNE, to, expected, 2);
        self.three(Opcode::SC | long, Self::FIRST, address, new);
        self.back(Opcode::BNE, Self::FIRST, Self::ZERO, top);
    }
}
