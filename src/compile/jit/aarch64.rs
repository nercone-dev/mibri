use super::{Frame, Label, Machine, Place, Register};
use crate::error::Result;
use crate::ir::{AtomicOp, BinaryOp, Scalar, UnaryOp};

/// The fixed bits of the instructions that [`AArch64`] writes. Registers,
/// conditions and numbers are put into them.
struct Opcode;

impl Opcode {
    /// Makes an instruction for integers work on 64 bits instead of 32.
    const WIDE: u32 = 1 << 31;
    /// Makes an instruction for floats work on `f64` instead of `f32`.
    const DOUBLE: u32 = 1 << 22;
    /// Makes a store a load.
    const LOAD: u32 = 1 << 22;
    /// Makes a load or store one of a register for floats.
    const FLOAT: u32 = 1 << 26;

    const ADD: u32 = 0x0B00_0000;
    const SUB: u32 = 0x4B00_0000;
    /// `SUB` that sets the flags: a comparison when it writes to no register.
    const SUBS: u32 = 0x6B00_0000;
    const AND: u32 = 0x0A00_0000;
    const ORR: u32 = 0x2A00_0000;
    const EOR: u32 = 0x4A00_0000;
    /// `a | !b`.
    const ORN: u32 = 0x2A20_0000;
    /// `ADD` of 64 bits whose first operand may be the stack pointer.
    const ADD_EXTENDED: u32 = 0x8B20_6000;
    const ADD_IMMEDIATE: u32 = 0x1100_0000;
    const SUB_IMMEDIATE: u32 = 0x5100_0000;
    const SUBS_IMMEDIATE: u32 = 0x7100_0000;
    /// `a ^ 1` of 32 bits.
    const EOR_ONE: u32 = 0x5200_0000;
    /// `a | 1 << n` of 32 bits; `32 - n` goes to bit 16.
    const ORR_BIT: u32 = 0x3200_0000;
    const MOVZ: u32 = 0x5280_0000;
    const MOVN: u32 = 0x1280_0000;
    const MOVK: u32 = 0x7280_0000;
    /// Moves a field of bits, and fills with zeros (`UBFM`) or with the sign
    /// (`SBFM`).
    const UBFM: u32 = 0x5300_0000;
    const SBFM: u32 = 0x1300_0000;
    /// `c + a * b`, and `c - a * b`.
    const MADD: u32 = 0x1B00_0000;
    const MSUB: u32 = 0x1B00_8000;
    /// `c + a * b` of 64 bits, from `a` and `b` of 32 bits without a sign.
    const UMADDL: u32 = 0x9BA0_0000;
    const UDIV: u32 = 0x1AC0_0800;
    const SDIV: u32 = 0x1AC0_0C00;
    const LSLV: u32 = 0x1AC0_2000;
    const LSRV: u32 = 0x1AC0_2400;
    const ASRV: u32 = 0x1AC0_2800;
    const CLZ: u32 = 0x5AC0_1000;
    const RBIT: u32 = 0x5AC0_0000;
    /// `a` if the condition holds, else `b` (`CSEL`), `b + 1` (`CSINC`) or `-b`
    /// (`CSNEG`).
    const CSEL: u32 = 0x1A80_0000;
    const CSINC: u32 = 0x1A80_0400;
    const CSNEG: u32 = 0x5A80_0400;

    const B: u32 = 0x1400_0000;
    const B_CONDITION: u32 = 0x5400_0000;
    const CBZ: u32 = 0x3400_0000;
    const CBNZ: u32 = 0x3500_0000;
    const RET: u32 = 0xD65F_03C0;

    /// A store at a base plus a number of scalars, and at a base plus a register.
    /// The size of the scalar goes to bit 30.
    const STORE_OFFSET: u32 = 0x3900_0000;
    const STORE_INDEXED: u32 = 0x3820_6800;
    /// A store at a base plus a number of bytes from -256 to 255, which goes to
    /// bit 12.
    const STORE_UNSCALED: u32 = 0x3800_0000;
    /// Makes `STORE_INDEXED` count the register in scalars instead of bytes.
    const SCALED: u32 = 1 << 12;
    /// Stores two registers of 32 bits; the offset in words goes to bit 15.
    const STP_WORDS: u32 = 0x2900_0000;
    /// Stores two registers of 64 bits below the base, which then points there.
    const STP_BEFORE: u32 = 0xA980_0000;
    /// Stores two registers of 64 bits, after which the base is 16 more.
    const STP_NEXT: u32 = 0xA880_0000;
    /// Loads two registers of 64 bits, after which the base is 16 more.
    const LDP_NEXT: u32 = 0xA8C0_0000;
    /// A load that watches the address, and a store that only happens if nothing
    /// else wrote there since. Of 32 bits; `LONG` makes them 64.
    const LDXR: u32 = 0x885F_7C00;
    const STXR: u32 = 0x8800_7C00;
    const LONG: u32 = 1 << 30;

    const FMOV: u32 = 0x1E20_4000;
    const FABS: u32 = 0x1E20_C000;
    const FNEG: u32 = 0x1E21_4000;
    const FSQRT: u32 = 0x1E21_C000;
    const FCVT_TO_DOUBLE: u32 = 0x1E22_C000;
    const FCVT_TO_SINGLE: u32 = 0x1E62_4000;
    /// Round to the nearest and even, up, down, and to zero.
    const FRINTN: u32 = 0x1E24_4000;
    const FRINTP: u32 = 0x1E24_C000;
    const FRINTM: u32 = 0x1E25_4000;
    const FRINTZ: u32 = 0x1E25_C000;
    const FMUL: u32 = 0x1E20_0800;
    const FDIV: u32 = 0x1E20_1800;
    const FADD: u32 = 0x1E20_2800;
    const FSUB: u32 = 0x1E20_3800;
    const FCMP: u32 = 0x1E20_2000;
    /// Compares if a condition holds, and else sets the flags to a number.
    const FCCMP: u32 = 0x1E20_0400;
    const FCSEL: u32 = 0x1E20_0C00;
    /// The bits of a float as an integer, and back. `WIDE | DOUBLE` for 64 bits.
    const FMOV_TO_INTEGER: u32 = 0x1E26_0000;
    const FMOV_FROM_INTEGER: u32 = 0x1E27_0000;
    const SCVTF: u32 = 0x1E22_0000;
    const UCVTF: u32 = 0x1E23_0000;
    /// To an integer towards zero: saturates, and gives zero for a NaN.
    const FCVTZS: u32 = 0x1E38_0000;
    const FCVTZU: u32 = 0x1E39_0000;
    /// Counts the ones of each of the low 8 bytes, and adds these bytes up.
    const CNT: u32 = 0x0E20_5800;
    const ADDV: u32 = 0x0E31_B800;
}

/// When an instruction with a condition acts, by the flags of a comparison.
struct Condition;

impl Condition {
    const EQ: u32 = 0;
    const NE: u32 = 1;
    /// Lower, without a sign.
    const LO: u32 = 3;
    /// Less, also of floats: false with a NaN.
    const MI: u32 = 4;
    const PL: u32 = 5;
    /// No NaN was compared.
    const VC: u32 = 7;
    /// Higher, and lower or the same, without a sign. `LS` is also less or equal
    /// of floats: false with a NaN.
    const HI: u32 = 8;
    const LS: u32 = 9;
    const LT: u32 = 11;
    /// Greater, also of floats: false with a NaN.
    const GT: u32 = 12;
    const LE: u32 = 13;

    /// The condition that holds when this one does not.
    const fn not(condition: u32) -> u32 {
        condition ^ 1
    }
}

/// A jump whose distance is written when the code is complete.
#[derive(Clone, Copy, Debug)]
struct Jump {
    /// The number of the instruction.
    at: usize,
    to: Label,
    /// The bits that the instruction has for the distance: 19 or 26.
    bits: u32,
}

/// Writes code for AArch64 as ARMv8.0-A has it, for the calling conventions of
/// AAPCS64 and of Apple and Windows, which differ in nothing that is used here.
///
/// `x0` keeps the arguments. `x16`, `x17`, `v30` and `v31` hold what a single
/// step needs for itself and nothing between steps. `x18` belongs to the system,
/// `x29` and `x30` to the frame. The frame is, from the stack pointer up: the
/// four inputs, the registers that are saved, the slots, the arrays.
#[derive(Debug)]
pub(super) struct AArch64 {
    code: Vec<u32>,
    /// The number of the instruction that each label stands before.
    labels: Vec<Option<usize>>,
    jumps: Vec<Jump>,
    far: bool,
    /// Where the first slot is, in bytes from the stack pointer.
    slots: u32,
    /// Where each array is, in bytes from the stack pointer.
    arrays: Vec<u32>,
    /// The registers that are saved, and whether each is one for floats.
    saved: Vec<(Register, bool)>,
}

impl AArch64 {
    const ARGUMENTS: Register = Register(0);
    /// For integers that a step needs for itself.
    const FIRST: Register = Register(16);
    const SECOND: Register = Register(17);
    /// For a float that a step needs for itself.
    const FLOAT: Register = Register(31);
    const FRAME: Register = Register(29);
    const LINK: Register = Register(30);
    /// Register 31 is the stack pointer where an instruction takes an address or
    /// adds a number, and zero elsewhere.
    const STACK: Register = Register(31);
    const ZERO: Register = Register(31);

    /// The bytes of the inputs in the frame.
    const INPUTS: u32 = 16;
    /// The stack is touched at least every so many bytes: the smallest page.
    const PAGE: u32 = 4096;

    fn emit(&mut self, word: u32) {
        self.code.push(word);
    }

    /// An instruction with one register that is written and one that is read.
    fn two(&mut self, op: u32, to: Register, a: Register) {
        self.emit(op | (a.0 as u32) << 5 | to.0 as u32);
    }

    /// An instruction with one register that is written and two that are read.
    fn three(&mut self, op: u32, to: Register, a: Register, b: Register) {
        self.emit(op | (b.0 as u32) << 16 | (a.0 as u32) << 5 | to.0 as u32);
    }

    /// As [`AArch64::three`], with a condition.
    fn choose(&mut self, op: u32, condition: u32, to: Register, a: Register, b: Register) {
        self.three(op | condition << 12, to, a, b);
    }

    /// A move of the bits `first..=last` of a field (see `UBFM`).
    fn field(&mut self, op: u32, wide: u32, to: Register, a: Register, first: u32, last: u32) {
        // (Instructions of 64 bits repeat that in bit 22.)
        self.two(op | wide | wide >> 9 | first << 16 | last << 10, to, a);
    }

    const fn wide(scalar: Scalar) -> u32 {
        if scalar.bytes() == 8 { Opcode::WIDE } else { 0 }
    }

    const fn double(scalar: Scalar) -> u32 {
        if matches!(scalar, Scalar::F64) { Opcode::DOUBLE } else { 0 }
    }

    /// The bits of an integer that is smaller than the registers compute with.
    const fn narrow(scalar: Scalar) -> Option<u32> {
        match scalar.bits() {
            bits @ (8 | 16) => Some(bits),
            _ => None,
        }
    }

    /// Cuts what a computation left above the bits of a small integer.
    fn wrap(&mut self, scalar: Scalar, register: Register) {
        if let Some(bits) = Self::narrow(scalar) {
            self.field(Opcode::UBFM, 0, register, register, 0, bits - 1);
        }
    }

    /// A register with the value as an integer of 32 or 64 bits with its sign:
    /// `to` for small integers with a sign, else `a` itself.
    fn signed(&mut self, scalar: Scalar, to: Register, a: Register) -> Register {
        match Self::narrow(scalar) {
            Some(bits) if scalar.is_signed() => {
                self.field(Opcode::SBFM, 0, to, a, 0, bits - 1);
                to
            }
            _ => a,
        }
    }

    /// A register with a distance for shifts that counts modulo the width, which
    /// the processor does by itself for 32 and 64 bits.
    fn distance(&mut self, scalar: Scalar, to: Register, b: Register) -> Register {
        match Self::narrow(scalar) {
            Some(bits) => {
                self.field(Opcode::UBFM, 0, to, b, 0, bits.trailing_zeros() - 1);
                to
            }
            None => b,
        }
    }

    /// Any number in a register for integers.
    fn immediate(&mut self, to: Register, value: u64) {
        let (wide, parts) = if value > u32::MAX as u64 { (Opcode::WIDE, 4) } else { (0, 2) };
        let part = |number: u32| (value >> (16 * number)) as u32 & 0xffff;
        // The parts that are not written are all zeros or all ones, whichever
        // leaves less to write.
        let ones = (0..parts).filter(|number| part(*number) == 0xffff).count();
        let zeros = (0..parts).filter(|number| part(*number) == 0).count();
        let (start, rest) = if ones > zeros { (Opcode::MOVN, 0xffff) } else { (Opcode::MOVZ, 0) };
        let mut started = false;
        for number in (0..parts).filter(|number| part(*number) != rest) {
            let (op, bits) = match started {
                false => (start, part(number) ^ rest),
                true => (Opcode::MOVK, part(number)),
            };
            self.emit(op | wide | number << 21 | bits << 5 | to.0 as u32);
            started = true;
        }
        if !started {
            self.emit(start | wide | to.0 as u32);
        }
    }

    /// `from + value`, where `from` may be the stack pointer.
    fn add(&mut self, to: Register, from: Register, value: i64) {
        let size = value.unsigned_abs();
        if size >= 1 << 24 {
            // (Sums of 64 bits wrap to the same address.)
            self.immediate(Self::SECOND, value as u64);
            return self.three(Opcode::ADD_EXTENDED, to, from, Self::SECOND);
        }
        let op = if value < 0 { Opcode::SUB_IMMEDIATE } else { Opcode::ADD_IMMEDIATE };
        let (low, high) = (size as u32 & 0xfff, size as u32 >> 12);
        let mut from = from;
        if low != 0 || high == 0 {
            self.two(op | Opcode::WIDE | low << 10, to, from);
            from = to;
        }
        if high != 0 {
            // (Bit 22 counts the number in units of 4096.)
            self.two(op | Opcode::WIDE | 1 << 22 | high << 10, to, from);
        }
    }

    /// Compares a register with zero.
    fn test(&mut self, wide: u32, a: Register) {
        self.two(Opcode::SUBS_IMMEDIATE | wide, Self::ZERO, a);
    }

    /// Compares two values of a type.
    fn compare(&mut self, scalar: Scalar, a: Register, b: Register) {
        if scalar.is_float() {
            return self.three(Opcode::FCMP | Self::double(scalar), Register(0), a, b);
        }
        let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::SECOND, b));
        self.three(Opcode::SUBS | Self::wide(scalar), Self::ZERO, a, b);
    }

    /// The condition under which a comparison of `a` and `b` says that `op`
    /// holds, or for `Min` and `Max` that `a` comes out.
    fn condition(op: BinaryOp, scalar: Scalar) -> u32 {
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
        self.choose(Opcode::CSINC, Condition::not(condition), to, Self::ZERO, Self::ZERO);
    }

    /// A jump back to an instruction that is near, with the bits of `op`.
    fn back(&mut self, op: u32, to: usize) {
        let distance = to as i64 - self.code.len() as i64;
        self.emit(op | (distance as u32 & 0x7ffff) << 5);
    }

    /// A jump under a condition; `unless` is the instruction that jumps when the
    /// condition does not hold.
    fn jump_if(&mut self, when: u32, unless: u32, to: Label) {
        if self.far {
            // The short jump skips one that reaches everything.
            self.emit(unless | 2 << 5);
            return self.jump(to);
        }
        self.jumps.push(Jump { at: self.code.len(), to, bits: 19 });
        self.emit(when);
    }

    /// The fixed bits of a load or store of a scalar.
    fn transfer(scalar: Scalar, load: bool) -> u32 {
        let float = if scalar.is_float() { Opcode::FLOAT } else { 0 };
        let load = if load { Opcode::LOAD } else { 0 };
        scalar.bytes().trailing_zeros() << 30 | float | load
    }

    /// A load or store of the scalar `index` of scalars that start at `base`.
    fn indexed(&mut self, transfer: u32, register: Register, base: Register, index: Register) {
        let scaled = if transfer >> 30 != 0 { Opcode::SCALED } else { 0 };
        self.three(Opcode::STORE_INDEXED | transfer | scaled, register, base, index);
    }

    /// The address of the element of a place.
    fn element(&mut self, to: Register, place: Place) {
        if place.stride.is_power_of_two() {
            let shift = place.stride.trailing_zeros();
            return self.three(Opcode::ADD | Opcode::WIDE | shift << 10, to, place.base, place.index);
        }
        self.immediate(to, place.stride as u64);
        self.emit(
            Opcode::UMADDL
                | (to.0 as u32) << 16
                | (place.base.0 as u32) << 10
                | (place.index.0 as u32) << 5
                | to.0 as u32,
        );
    }

    /// A load or store of a scalar of a buffer.
    fn access(&mut self, transfer: u32, bytes: u32, register: Register, place: Place) {
        if place.offset == 0 && place.stride == bytes {
            return self.indexed(transfer, register, place.base, place.index);
        }
        self.element(Self::FIRST, place);
        // The instruction has room for a small number of scalars, or for a few
        // bytes in both directions.
        let scalars = place.offset / bytes as i64;
        if place.offset % bytes as i64 == 0 && (0..4096).contains(&scalars) {
            return self.two(Opcode::STORE_OFFSET | transfer | (scalars as u32) << 10, register, Self::FIRST);
        }
        if (-256..256).contains(&place.offset) {
            let bytes = place.offset as u32 & 0x1ff;
            return self.two(Opcode::STORE_UNSCALED | transfer | bytes << 12, register, Self::FIRST);
        }
        self.add(Self::FIRST, Self::FIRST, place.offset);
        self.two(Opcode::STORE_OFFSET | transfer, register, Self::FIRST);
    }

    /// A load or store of 8 bytes of the frame.
    fn frame(&mut self, load: bool, float: bool, register: Register, offset: u32) {
        let transfer = Self::transfer(if float { Scalar::F64 } else { Scalar::U64 }, load);
        if offset.is_multiple_of(8) && offset / 8 < 4096 {
            return self.two(Opcode::STORE_OFFSET | transfer | (offset / 8) << 10, register, Self::STACK);
        }
        self.add(Self::FIRST, Self::STACK, offset as i64);
        self.two(Opcode::STORE_OFFSET | transfer, register, Self::FIRST);
    }

    /// Makes room for a frame of `bytes` bytes, and fills what is fixed in it.
    fn enter(&mut self, bytes: u32, arrays: u32, array_bytes: u32) {
        let pair = |first: Register, second: Register| (second.0 as u32) << 10 | first.0 as u32;
        let stack = (Self::STACK.0 as u32) << 5;
        // -16, in units of 8 bytes.
        self.emit(Opcode::STP_BEFORE | 0x7e << 15 | stack | pair(Self::FRAME, Self::LINK));
        self.two(Opcode::ADD_IMMEDIATE | Opcode::WIDE, Self::FRAME, Self::STACK);

        // The stack grows by pages that the system notices when they are touched
        // in order, and ends with a page that stops what goes too far.
        let (pages, rest) = (bytes / Self::PAGE, bytes % Self::PAGE);
        if pages > 0 {
            self.immediate(Self::FIRST, pages as u64);
            let top = self.code.len();
            self.two(Opcode::SUB_IMMEDIATE | Opcode::WIDE | 1 << 22 | 1 << 10, Self::STACK, Self::STACK);
            self.frame(false, false, Self::ZERO, 0);
            self.two(Opcode::SUBS_IMMEDIATE | Opcode::WIDE | 1 << 10, Self::FIRST, Self::FIRST);
            self.back(Opcode::B_CONDITION | Condition::NE, top);
        }
        if rest > 0 {
            self.two(Opcode::SUB_IMMEDIATE | Opcode::WIDE | rest << 10, Self::STACK, Self::STACK);
        }

        // The inputs arrive in the registers 1 to 4, as numbers of 32 bits.
        self.emit(Opcode::STP_WORDS | stack | pair(Register(1), Register(2)));
        self.emit(Opcode::STP_WORDS | 2 << 15 | stack | pair(Register(3), Register(4)));
        for (number, (register, float)) in self.saved.clone().into_iter().enumerate() {
            self.frame(false, float, register, Self::INPUTS + 8 * number as u32);
        }
        if array_bytes > 0 {
            // Arrays start as zeros, as the interpreter has them.
            self.add(Self::FIRST, Self::STACK, arrays as i64);
            self.immediate(Self::SECOND, array_bytes as u64 / 16);
            let top = self.code.len();
            self.emit(Opcode::STP_NEXT | 2 << 15 | (Self::FIRST.0 as u32) << 5 | pair(Self::ZERO, Self::ZERO));
            self.two(Opcode::SUBS_IMMEDIATE | Opcode::WIDE | 1 << 10, Self::SECOND, Self::SECOND);
            self.back(Opcode::B_CONDITION | Condition::NE, top);
        }
    }

    fn binary_float(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let double = Self::double(scalar);
        let op = match op {
            BinaryOp::Add => Opcode::FADD,
            BinaryOp::Sub => Opcode::FSUB,
            BinaryOp::Mul => Opcode::FMUL,
            BinaryOp::Div => Opcode::FDIV,
            BinaryOp::Min | BinaryOp::Max => {
                // `b` if it is less (or more) than `a`, or if `a` is a NaN: then
                // nothing is compared, and the flags are set so that the
                // condition holds.
                let (condition, flags) = if op == BinaryOp::Min { (Condition::MI, 0b1000) } else { (Condition::GT, 0) };
                self.three(Opcode::FCMP | double, Register(0), a, a);
                self.choose(Opcode::FCCMP | double | flags, Condition::VC, Register(0), b, a);
                return self.choose(Opcode::FCSEL | double, condition, to, b, a);
            }
            _ => {
                self.compare(scalar, a, b);
                return self.set(Self::condition(op, scalar), to);
            }
        };
        self.three(op | double, to, a, b);
    }

    /// The largest (and then the least) number of a small integer if a number of
    /// 32 bits is outside of its range.
    fn clamp(&mut self, scalar: Scalar, to: Register) {
        let signed = scalar.is_signed();
        self.immediate(Self::FIRST, scalar.mask() >> signed as u32);
        self.three(Opcode::SUBS, Self::ZERO, to, Self::FIRST);
        let below = if signed { Condition::LT } else { Condition::LO };
        self.choose(Opcode::CSEL, below, to, to, Self::FIRST);
        if signed {
            self.three(Opcode::ORN, Self::FIRST, Self::ZERO, Self::FIRST);
            self.three(Opcode::SUBS, Self::ZERO, to, Self::FIRST);
            self.choose(Opcode::CSEL, Condition::GT, to, to, Self::FIRST);
        }
        self.wrap(scalar, to);
    }
}

impl Machine for AArch64 {
    // First the registers that a function may change, then those that it saves.
    const INTEGERS: &'static [Register] = &[
        Register(1),
        Register(2),
        Register(3),
        Register(4),
        Register(5),
        Register(6),
        Register(7),
        Register(8),
        Register(13),
        Register(14),
        Register(15),
        Register(19),
        Register(20),
        Register(21),
        Register(22),
        Register(23),
        Register(24),
        Register(25),
        Register(26),
        Register(27),
        Register(28),
    ];
    const FLOATS: &'static [Register] = &[
        Register(0),
        Register(1),
        Register(2),
        Register(3),
        Register(4),
        Register(5),
        Register(6),
        Register(7),
        Register(16),
        Register(17),
        Register(18),
        Register(19),
        Register(20),
        Register(21),
        Register(22),
        Register(23),
        Register(24),
        Register(25),
        Register(26),
        Register(8),
        Register(9),
        Register(10),
        Register(11),
        Register(12),
        Register(13),
        Register(14),
        Register(15),
    ];
    const INTEGER_SCRATCH: [Register; 4] = [Register(9), Register(10), Register(11), Register(12)];
    const FLOAT_SCRATCH: [Register; 3] = [Register(27), Register(28), Register(29)];

    fn supported() -> Result<()> {
        // Every processor has what ARMv8.0-A has.
        Ok(())
    }

    fn new(frame: &Frame, far: bool) -> Self {
        // A function saves the registers 19 to 28 for integers, and the low
        // halves of 8 to 15 for floats.
        let integers = frame.integers.iter().filter(|register| register.0 >= 19).map(|register| (*register, false));
        let floats =
            frame.floats.iter().filter(|register| (8..16).contains(&register.0)).map(|register| (*register, true));
        let saved: Vec<(Register, bool)> = integers.chain(floats).collect();
        let slots = Self::INPUTS + 8 * saved.len() as u32;
        let first = (slots + 8 * frame.slots).next_multiple_of(16);
        let arrays = frame.arrays.iter().map(|start| first + start).collect();
        let mut machine = Self { code: Vec::new(), labels: Vec::new(), jumps: Vec::new(), far, slots, arrays, saved };
        machine.enter(first + frame.array_bytes, first, frame.array_bytes);
        machine
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        for (number, (register, float)) in self.saved.clone().into_iter().enumerate() {
            self.frame(true, float, register, Self::INPUTS + 8 * number as u32);
        }
        self.two(Opcode::ADD_IMMEDIATE | Opcode::WIDE, Self::STACK, Self::FRAME);
        let pair = (Self::LINK.0 as u32) << 10 | Self::FRAME.0 as u32;
        self.emit(Opcode::LDP_NEXT | 2 << 15 | (Self::STACK.0 as u32) << 5 | pair);
        self.emit(Opcode::RET);

        for jump in &self.jumps {
            let distance = (*self.labels.get(jump.to.0 as usize)?)? as i64 - jump.at as i64;
            let reach = 1i64 << (jump.bits - 1);
            if !(-reach..reach).contains(&distance) {
                return None;
            }
            let distance = distance as u32 & ((1 << jump.bits) - 1);
            self.code[jump.at] |= if jump.bits == 19 { distance << 5 } else { distance };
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
        self.jumps.push(Jump { at: self.code.len(), to, bits: 26 });
        self.emit(Opcode::B);
    }

    fn jump_unless(&mut self, condition: Register, to: Label) {
        self.jump_if(Opcode::CBZ | condition.0 as u32, Opcode::CBNZ | condition.0 as u32, to);
    }

    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label) {
        self.compare(scalar, counter, end);
        let below = Self::condition(BinaryOp::Lt, scalar);
        self.jump_if(Opcode::B_CONDITION | below, Opcode::B_CONDITION | Condition::not(below), to);
    }

    fn increment(&mut self, scalar: Scalar, counter: Register) {
        self.two(Opcode::ADD_IMMEDIATE | Self::wide(scalar) | 1 << 10, counter, counter);
        self.wrap(scalar, counter);
    }

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64) {
        if !scalar.is_float() {
            return self.immediate(to, bits);
        }
        let from = match bits {
            0 => Self::ZERO,
            _ => {
                self.immediate(Self::FIRST, bits);
                Self::FIRST
            }
        };
        self.bitcast(scalar.unsigned(), scalar, to, from);
    }

    fn copy(&mut self, scalar: Scalar, to: Register, from: Register) {
        match scalar.is_float() {
            true => self.two(Opcode::FMOV | Opcode::DOUBLE, to, from),
            false => self.three(Opcode::ORR | Opcode::WIDE, to, Self::ZERO, from),
        }
    }

    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register) {
        self.frame(false, scalar.is_float(), from, self.slots + 8 * slot);
    }

    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32) {
        self.frame(true, scalar.is_float(), to, self.slots + 8 * slot);
    }

    fn argument(&mut self, to: Register, slot: u32, shift: u32, bits: u32) {
        let load = Opcode::STORE_OFFSET | 3 << 30 | Opcode::LOAD;
        if slot < 4096 {
            self.two(load | slot << 10, to, Self::ARGUMENTS);
        } else {
            self.add(to, Self::ARGUMENTS, 8 * slot as i64);
            self.two(load, to, to);
        }
        if bits < u64::BITS {
            self.field(Opcode::UBFM, Opcode::WIDE, to, to, shift, shift + bits - 1);
        }
    }

    fn input(&mut self, to: Register, input: u32) {
        self.two(Opcode::STORE_OFFSET | 2 << 30 | Opcode::LOAD | input << 10, to, Self::STACK);
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        let (wide, double) = (Self::wide(scalar), Self::double(scalar));
        if scalar.is_float() {
            let op = match op {
                UnaryOp::Neg => Opcode::FNEG,
                UnaryOp::Abs => Opcode::FABS,
                UnaryOp::Sqrt => Opcode::FSQRT,
                UnaryOp::Floor => Opcode::FRINTM,
                UnaryOp::Ceil => Opcode::FRINTP,
                UnaryOp::Trunc => Opcode::FRINTZ,
                _ => Opcode::FRINTN,
            };
            return self.two(op | double, to, a);
        }
        match op {
            UnaryOp::Neg => self.three(Opcode::SUB | wide, to, Self::ZERO, a),
            UnaryOp::Not if scalar == Scalar::Bool => self.two(Opcode::EOR_ONE, to, a),
            UnaryOp::Not => self.three(Opcode::ORN | wide, to, Self::ZERO, a),
            UnaryOp::Abs => {
                let a = self.signed(scalar, Self::FIRST, a);
                self.test(wide, a);
                self.choose(Opcode::CSNEG | wide, Condition::PL, to, a, a);
            }
            UnaryOp::CountOnes => {
                // Only registers for floats count ones, byte by byte.
                self.two(Opcode::FMOV_FROM_INTEGER | Opcode::WIDE | Opcode::DOUBLE, Self::FLOAT, a);
                self.two(Opcode::CNT, Self::FLOAT, Self::FLOAT);
                self.two(Opcode::ADDV, Self::FLOAT, Self::FLOAT);
                self.two(Opcode::FMOV_TO_INTEGER, to, Self::FLOAT);
            }
            UnaryOp::LeadingZeros => {
                self.two(Opcode::CLZ | wide, to, a);
                if let Some(bits) = Self::narrow(scalar) {
                    self.two(Opcode::SUB_IMMEDIATE | (u32::BITS - bits) << 10, to, to);
                }
            }
            _ => {
                // The zeros at the low end are those at the high end of the bits
                // in reverse. A one above a small integer ends the count there.
                let a = match Self::narrow(scalar) {
                    Some(bits) => {
                        self.two(Opcode::ORR_BIT | (u32::BITS - bits) << 16, Self::FIRST, a);
                        Self::FIRST
                    }
                    None => a,
                };
                self.two(Opcode::RBIT | wide, to, a);
                self.two(Opcode::CLZ | wide, to, to);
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
        let wide = Self::wide(scalar);
        match op {
            BinaryOp::Add => self.three(Opcode::ADD | wide, to, a, b),
            BinaryOp::Sub => self.three(Opcode::SUB | wide, to, a, b),
            BinaryOp::Mul => self.three(Opcode::MADD | wide | (Self::ZERO.0 as u32) << 10, to, a, b),
            BinaryOp::And => self.three(Opcode::AND | wide, to, a, b),
            BinaryOp::Or => self.three(Opcode::ORR | wide, to, a, b),
            BinaryOp::Xor => self.three(Opcode::EOR | wide, to, a, b),
            BinaryOp::Div | BinaryOp::Rem => {
                // The processor divides by zero to zero, and the least number by
                // -1 to itself.
                let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::SECOND, b));
                let divide = if scalar.is_signed() { Opcode::SDIV } else { Opcode::UDIV };
                self.three(divide | wide, to, a, b);
                if op == BinaryOp::Rem {
                    // `a - to * b`, which would be `a` for a divisor of zero.
                    self.three(Opcode::MSUB | wide | (a.0 as u32) << 10, to, to, b);
                    self.test(wide, b);
                    self.choose(Opcode::CSEL | wide, Condition::EQ, to, Self::ZERO, to);
                }
            }
            BinaryOp::Shl => {
                let distance = self.distance(scalar, Self::FIRST, b);
                self.three(Opcode::LSLV | wide, to, a, distance);
            }
            BinaryOp::Shr => {
                let distance = self.distance(scalar, Self::FIRST, b);
                let a = self.signed(scalar, Self::SECOND, a);
                let shift = if scalar.is_signed() { Opcode::ASRV } else { Opcode::LSRV };
                self.three(shift | wide, to, a, distance);
            }
            BinaryOp::Min | BinaryOp::Max => {
                self.compare(scalar, a, b);
                self.choose(Opcode::CSEL | wide, Self::condition(op, scalar), to, a, b);
            }
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le => {
                self.compare(scalar, a, b);
                self.set(Self::condition(op, scalar), to);
            }
        }
        if matches!(
            op,
            BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Rem
                | BinaryOp::Shl
                | BinaryOp::Shr
        ) {
            self.wrap(scalar, to);
        }
    }

    fn select(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register) {
        self.test(0, condition);
        let op = if scalar.is_float() { Opcode::FCSEL | Self::double(scalar) } else { Opcode::CSEL | Opcode::WIDE };
        self.choose(op, Condition::NE, to, a, b);
    }

    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float()) {
            (true, true) => match (from, scalar) {
                (Scalar::F32, Scalar::F64) => self.two(Opcode::FCVT_TO_DOUBLE, to, a),
                (Scalar::F64, Scalar::F32) => self.two(Opcode::FCVT_TO_SINGLE, to, a),
                _ => self.copy(scalar, to, a),
            },
            (false, true) if from.is_signed() => {
                let a = self.signed(from, Self::FIRST, a);
                self.two(Opcode::SCVTF | Self::wide(from) | Self::double(scalar), to, a);
            }
            // Without a sign, the 64 bits of the register are the number.
            (false, true) => self.two(Opcode::UCVTF | Opcode::WIDE | Self::double(scalar), to, a),
            (true, false) => {
                let convert = if scalar.is_signed() { Opcode::FCVTZS } else { Opcode::FCVTZU };
                self.two(convert | Self::wide(scalar) | Self::double(from), to, a);
                if Self::narrow(scalar).is_some() {
                    self.clamp(scalar, to);
                }
            }
            (false, false) if from.is_signed() && scalar.bits() > from.bits() => {
                self.field(Opcode::SBFM, Self::wide(scalar), to, a, 0, from.bits() - 1);
                self.wrap(scalar, to);
            }
            (false, false) if scalar.bits() < from.bits() => self.field(Opcode::UBFM, 0, to, a, 0, scalar.bits() - 1),
            (false, false) => self.copy(scalar, to, a),
        }
    }

    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        let size = if scalar.bytes() == 8 { Opcode::WIDE | Opcode::DOUBLE } else { 0 };
        match (from.is_float(), scalar.is_float()) {
            (true, false) => self.two(Opcode::FMOV_TO_INTEGER | size, to, a),
            (false, true) => self.two(Opcode::FMOV_FROM_INTEGER | size, to, a),
            _ => self.copy(scalar, to, a),
        }
    }

    fn load(&mut self, scalar: Scalar, to: Register, place: Place) {
        self.access(Self::transfer(scalar, true), scalar.bytes(), to, place);
    }

    fn store(&mut self, scalar: Scalar, place: Place, value: Register) {
        self.access(Self::transfer(scalar, false), scalar.bytes(), value, place);
    }

    fn address(&mut self, to: Register, place: Place) {
        self.element(to, place);
        if place.offset != 0 {
            self.add(to, to, place.offset);
        }
    }

    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register) {
        self.add(Self::FIRST, Self::STACK, self.arrays[array as usize] as i64);
        self.indexed(Self::transfer(scalar, true), to, Self::FIRST, index);
    }

    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register) {
        self.add(Self::FIRST, Self::STACK, self.arrays[array as usize] as i64);
        self.indexed(Self::transfer(scalar, false), value, Self::FIRST, index);
    }

    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register) {
        let (wide, long) = (Self::wide(scalar), if scalar.bytes() == 8 { Opcode::LONG } else { 0 });
        let top = self.code.len();
        self.two(Opcode::LDXR | long, to, address);
        let new = match op {
            AtomicOp::Exchange => value,
            AtomicOp::Min | AtomicOp::Max => {
                let op = if op == AtomicOp::Min { BinaryOp::Min } else { BinaryOp::Max };
                self.three(Opcode::SUBS | wide, Self::ZERO, to, value);
                self.choose(Opcode::CSEL | wide, Self::condition(op, scalar), Self::FIRST, to, value);
                Self::FIRST
            }
            _ => {
                let op = match op {
                    AtomicOp::Add => Opcode::ADD,
                    AtomicOp::And => Opcode::AND,
                    AtomicOp::Or => Opcode::ORR,
                    _ => Opcode::EOR,
                };
                self.three(op | wide, Self::FIRST, to, value);
                Self::FIRST
            }
        };
        // The store tells in `SECOND` whether another thread came between: then
        // everything is done again.
        self.three(Opcode::STXR | long, new, address, Self::SECOND);
        self.back(Opcode::CBNZ | Self::SECOND.0 as u32, top);
    }

    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register) {
        let (wide, long) = (Self::wide(scalar), if scalar.bytes() == 8 { Opcode::LONG } else { 0 });
        let top = self.code.len();
        self.two(Opcode::LDXR | long, to, address);
        self.three(Opcode::SUBS | wide, Self::ZERO, to, expected);
        // Another value stays: the store and the jump back are skipped.
        self.emit(Opcode::B_CONDITION | 3 << 5 | Condition::NE);
        self.three(Opcode::STXR | long, new, address, Self::SECOND);
        self.back(Opcode::CBNZ | Self::SECOND.0 as u32, top);
    }
}
