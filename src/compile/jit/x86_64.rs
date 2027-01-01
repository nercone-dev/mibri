use super::{Frame, Label, Machine, Place, Register};
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, BinaryOp, Scalar, UnaryOp};

/// The instructions that [`X86_64`] writes: the last byte of the opcode, with
/// what comes before it in the bits above. Registers, addresses and numbers
/// follow in bytes of their own.
struct Opcode;

impl Opcode {
    /// The opcode comes after the byte `0F`, or after `0F 3A`.
    const ESCAPE: u32 = 1 << 8;
    const ESCAPE_NUMBER: u32 = 3 << 8;
    /// The operands are bytes: the low byte of every register is only reached
    /// with the byte that names more registers.
    const BYTE: u32 = 1 << 12;
    /// The byte before everything else, which chooses `f32` or `f64` for
    /// instructions of floats, and 16 bits for those of integers.
    const SINGLE: u32 = 0xF3 << 16;
    const DOUBLE: u32 = 0xF2 << 16;
    const SHORT: u32 = 0x66 << 16;

    /// A register from an operand, and an operand from a register.
    const MOV: u32 = 0x8B;
    const MOV_STORE: u32 = 0x89;
    const MOV_STORE_BYTE: u32 = 0x88 | Self::BYTE;
    const MOV_STORE_SHORT: u32 = 0x89 | Self::SHORT;
    /// A number into a register, whose low bits are added to the opcode.
    const MOV_NUMBER: u32 = 0xB8;
    /// A small operand with zeros above (`MOVZX`), or with its sign (`MOVSX`).
    const MOVZX_BYTE: u32 = Self::ESCAPE | 0xB6 | Self::BYTE;
    const MOVZX_SHORT: u32 = Self::ESCAPE | 0xB7;
    const MOVSX_BYTE: u32 = Self::ESCAPE | 0xBE | Self::BYTE;
    const MOVSX_SHORT: u32 = Self::ESCAPE | 0xBF;
    const MOVSXD: u32 = 0x63;
    const ADD: u32 = 0x03;
    const OR: u32 = 0x0B;
    const AND: u32 = 0x23;
    const SUB: u32 = 0x2B;
    const XOR: u32 = 0x33;
    const CMP: u32 = 0x3B;
    const TEST: u32 = 0x85;
    const IMUL: u32 = Self::ESCAPE | 0xAF;
    const OR_BYTE: u32 = 0x0A | Self::BYTE;
    const AND_BYTE: u32 = 0x22 | Self::BYTE;
    /// An operation with a number of 32 bits, or of 8 bits with a sign. Which
    /// one, says the number in the place of the register.
    const NUMBER: u32 = 0x81;
    const NUMBER_BYTE: u32 = 0x83;
    const ADD_NUMBER: u8 = 0;
    const AND_NUMBER: u8 = 4;
    const SUB_NUMBER: u8 = 5;
    const XOR_NUMBER: u8 = 6;
    const CMP_NUMBER: u8 = 7;
    /// An operation on one operand, chosen in the same way.
    const UNARY: u32 = 0xF7;
    const NOT: u8 = 2;
    const NEG: u8 = 3;
    const DIV: u8 = 6;
    const IDIV: u8 = 7;
    /// A shift by the low byte of `COUNT`, or by a number that follows.
    const SHIFT: u32 = 0xD3;
    const SHIFT_NUMBER: u32 = 0xC1;
    const SHL: u8 = 4;
    const SHR: u8 = 5;
    const SAR: u8 = 7;
    /// Fills `SECOND` with the sign of `FIRST`, before a division.
    const CDQ: u32 = 0x99;
    /// One or zero in a byte (`SET`), a move (`CMOV`) and a jump under a
    /// condition, which is added to the opcode.
    const SET: u32 = Self::ESCAPE | 0x90 | Self::BYTE;
    const CMOV: u32 = Self::ESCAPE | 0x40;
    const JUMP_IF: u32 = Self::ESCAPE | 0x80;
    const JUMP: u32 = 0xE9;
    /// Jumps over at most 127 bytes.
    const SKIP_IF: u8 = 0x70;
    const SKIP: u8 = 0xEB;
    /// The number of the lowest and of the highest one. Zero has none, which
    /// the flags say.
    const BSF: u32 = Self::ESCAPE | 0xBC;
    const BSR: u32 = Self::ESCAPE | 0xBD;
    const POPCNT: u32 = Self::SINGLE | Self::ESCAPE | 0xB8;
    /// The address of an operand.
    const LEA: u32 = 0x8D;
    /// Exchanges a register with memory, which no other thread sees half of.
    const XCHG: u32 = 0x87;
    /// With `LOCK` before them: adds a register to memory and gives the old
    /// value (`XADD`), and stores a register if memory holds what `FIRST` does,
    /// or else loads `FIRST` (`CMPXCHG`).
    const XADD: u32 = Self::ESCAPE | 0xC1;
    const CMPXCHG: u32 = Self::ESCAPE | 0xB1;
    const LOCK: u8 = 0xF0;
    const RET: u8 = 0xC3;

    /// Moves of one float, with `SINGLE` or `DOUBLE`, and of a whole register.
    const MOVS: u32 = Self::ESCAPE | 0x10;
    const MOVS_STORE: u32 = Self::ESCAPE | 0x11;
    const MOVAPS: u32 = Self::ESCAPE | 0x28;
    const MOVUPS: u32 = Self::ESCAPE | 0x10;
    const MOVUPS_STORE: u32 = Self::ESCAPE | 0x11;
    /// The bits of a float from an integer, and back.
    const MOVD_FROM_INTEGER: u32 = Self::SHORT | Self::ESCAPE | 0x6E;
    const MOVD_TO_INTEGER: u32 = Self::SHORT | Self::ESCAPE | 0x7E;
    const SQRTS: u32 = Self::ESCAPE | 0x51;
    const ADDS: u32 = Self::ESCAPE | 0x58;
    const MULS: u32 = Self::ESCAPE | 0x59;
    const SUBS: u32 = Self::ESCAPE | 0x5C;
    /// The second operand comes out unless the first is less (`MINS`) or more
    /// (`MAXS`): so also if one of them is a NaN, and for zeros of both signs.
    const MINS: u32 = Self::ESCAPE | 0x5D;
    const DIVS: u32 = Self::ESCAPE | 0x5E;
    const MAXS: u32 = Self::ESCAPE | 0x5F;
    /// Compares floats: `f32` as it is, `f64` with `SHORT`.
    const UCOMIS: u32 = Self::ESCAPE | 0x2E;
    const CVTSI2S: u32 = Self::ESCAPE | 0x2A;
    /// To an integer towards zero. What does not fit, and a NaN, give the least
    /// integer.
    const CVTTS2SI: u32 = Self::ESCAPE | 0x2C;
    /// To the other type of float; the byte before says which the operand is.
    const CVTS2S: u32 = Self::ESCAPE | 0x5A;
    const ANDPS: u32 = Self::ESCAPE | 0x54;
    const XORPS: u32 = Self::ESCAPE | 0x57;
    /// Rounds an `f32` in the way that the byte after it says; one more is the
    /// same for `f64`. (SSE4.1)
    const ROUNDS: u32 = Self::SHORT | Self::ESCAPE_NUMBER | 0x0A;
}

/// When an instruction with a condition acts, by the flags of a comparison.
struct Condition;

impl Condition {
    /// Below, and above or the same, without a sign. A comparison of floats with
    /// a NaN says below.
    const B: u32 = 2;
    const AE: u32 = 3;
    const E: u32 = 4;
    const NE: u32 = 5;
    /// Below or the same, and above, without a sign.
    const BE: u32 = 6;
    const A: u32 = 7;
    const S: u32 = 8;
    const NS: u32 = 9;
    /// A NaN was compared (`P`), or none was (`NP`).
    const P: u32 = 10;
    const NP: u32 = 11;
    const L: u32 = 12;
    const LE: u32 = 14;
    const G: u32 = 15;
}

/// A jump whose distance is written when the code is complete.
#[derive(Clone, Copy, Debug)]
struct Jump {
    /// Where the four bytes of the distance are.
    at: usize,
    to: Label,
}

/// Where an instruction finds an operand in memory: at
/// `base + (index << shift) + offset`.
#[derive(Clone, Copy, Debug)]
struct Address {
    base: Register,
    index: Option<(Register, u32)>,
    offset: i32,
}

/// Writes code for x86-64 with SSE4.1 and POPCNT, for the calling conventions of
/// System V (`WINDOWS` is false) and of Windows.
///
/// `rdi` keeps the arguments. `rax`, `rcx`, `rdx`, `xmm0` and `xmm1` hold what a
/// single step needs for itself and nothing between steps: divisions, shifts and
/// exchanges are tied to the first three. `rsp` stays where it is after the
/// start. The frame is, from the stack pointer up: the four inputs, the
/// registers that are saved, the slots, the arrays.
#[derive(Debug)]
pub(super) struct X86_64<const WINDOWS: bool> {
    code: Vec<u8>,
    /// Where each label stands, in bytes from the start.
    labels: Vec<Option<usize>>,
    jumps: Vec<Jump>,
    /// Whether a jump over a few instructions did not reach, which is a mistake
    /// of this machine: then there is no code.
    broken: bool,
    /// The size of the frame.
    bytes: u32,
    /// Where the first slot is, in bytes from the stack pointer.
    slots: u32,
    /// Where each array is, in bytes from the stack pointer.
    arrays: Vec<u32>,
    /// The registers that are saved, whether each is one for floats, and where
    /// it is in the frame.
    saved: Vec<(Register, bool, u32)>,
}

impl<const WINDOWS: bool> X86_64<WINDOWS> {
    const ARGUMENTS: Register = Register(7);
    /// For integers that a step needs for itself: `rax`, `rdx` and `rcx`.
    const FIRST: Register = Register(0);
    const SECOND: Register = Register(2);
    /// Shifts take their distance from here.
    const COUNT: Register = Register(1);
    /// For floats that a step needs for itself.
    const FLOAT: Register = Register(0);
    const OTHER: Register = Register(1);
    const STACK: Register = Register(4);

    /// The bytes of the inputs in the frame.
    const INPUTS: u32 = 16;
    /// The stack is touched at least every so many bytes: the smallest page.
    const PAGE: u32 = 4096;

    fn byte(&mut self, byte: u8) {
        self.code.push(byte);
    }

    fn long(&mut self, number: u32) {
        self.code.extend(number.to_le_bytes());
    }

    /// What an instruction starts with: the byte that chooses a size, the byte
    /// that names the high registers and 64 bits, and the opcode.
    fn start(&mut self, op: u32, wide: bool, register: Register, index: Register, base: Register) {
        if op >> 16 != 0 {
            self.byte((op >> 16) as u8);
        }
        let high = (wide as u8) << 3 | (register.0 >> 3) << 2 | (index.0 >> 3) << 1 | base.0 >> 3;
        if high != 0 || op & Opcode::BYTE != 0 {
            self.byte(0x40 | high);
        }
        if op & Opcode::ESCAPE != 0 {
            self.byte(0x0F);
        }
        if op & Opcode::ESCAPE_NUMBER == Opcode::ESCAPE_NUMBER {
            self.byte(0x3A);
        }
        self.byte(op as u8);
    }

    /// An instruction with two registers. Which of them is written depends on
    /// the opcode: mostly the first.
    fn two(&mut self, op: u32, wide: bool, register: Register, other: Register) {
        self.start(op, wide, register, Register(0), other);
        self.byte(0xC0 | (register.0 & 7) << 3 | other.0 & 7);
    }

    /// An instruction with one register, where the opcode has a number in the
    /// place of the other.
    fn one(&mut self, op: u32, wide: bool, number: u8, register: Register) {
        self.two(op, wide, Register(number), register);
    }

    /// An instruction with a register and an operand in memory.
    fn memory(&mut self, op: u32, wide: bool, register: Register, address: Address) {
        self.start(op, wide, register, address.index.map_or(Register(0), |(index, _)| index), address.base);
        let (register, base) = ((register.0 & 7) << 3, address.base.0 & 7);
        // Without an offset, the base 5 would mean something else.
        let offset = match address.offset {
            0 if base != 5 => 0x00,
            -128..128 => 0x40,
            _ => 0x80,
        };
        match address.index {
            Some((index, shift)) => {
                self.byte(offset | register | 4);
                self.byte((shift as u8) << 6 | (index.0 & 7) << 3 | base);
            }
            // The base 4 needs the byte for an index, which then says "none".
            None if base == 4 => {
                self.byte(offset | register | 4);
                self.byte(0x24);
            }
            None => self.byte(offset | register | base),
        }
        match offset {
            0x40 => self.byte(address.offset as u8),
            0x80 => self.long(address.offset as u32),
            _ => {}
        }
    }

    /// An operation of a register with a number (see `Opcode::NUMBER`).
    fn number(&mut self, operation: u8, wide: bool, register: Register, number: i32) {
        match i8::try_from(number) {
            Ok(small) => {
                self.one(Opcode::NUMBER_BYTE, wide, operation, register);
                self.byte(small as u8);
            }
            Err(_) => {
                self.one(Opcode::NUMBER, wide, operation, register);
                self.long(number as u32);
            }
        }
    }

    const fn wide(scalar: Scalar) -> bool {
        scalar.bytes() == 8
    }

    const fn double(scalar: Scalar) -> u32 {
        if matches!(scalar, Scalar::F64) { Opcode::DOUBLE } else { Opcode::SINGLE }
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
        match Self::narrow(scalar) {
            Some(8) => self.two(Opcode::MOVZX_BYTE, false, register, register),
            Some(_) => self.two(Opcode::MOVZX_SHORT, false, register, register),
            None => {}
        }
    }

    /// A register with the value as an integer of 32 or 64 bits with its sign:
    /// `to` for small integers with a sign, else `a` itself.
    fn signed(&mut self, scalar: Scalar, to: Register, a: Register) -> Register {
        match Self::narrow(scalar) {
            Some(bits) if scalar.is_signed() => {
                self.two(if bits == 8 { Opcode::MOVSX_BYTE } else { Opcode::MOVSX_SHORT }, false, to, a);
                to
            }
            _ => a,
        }
    }

    /// Puts a distance for shifts into `COUNT`. It counts modulo the width,
    /// which the processor does by itself for 32 and 64 bits.
    fn distance(&mut self, scalar: Scalar, b: Register) {
        self.two(Opcode::MOV, false, Self::COUNT, b);
        if let Some(bits) = Self::narrow(scalar) {
            self.number(Opcode::AND_NUMBER, false, Self::COUNT, bits as i32 - 1);
        }
    }

    /// Any number in a register for integers. The flags stay as they are.
    fn immediate(&mut self, to: Register, value: u64) {
        let wide = value > u32::MAX as u64;
        self.start(Opcode::MOV_NUMBER + (to.0 as u32 & 7), wide, Register(0), Register(0), to);
        match wide {
            true => self.code.extend(value.to_le_bytes()),
            false => self.long(value as u32),
        }
    }

    /// Compares a register with zero.
    fn test(&mut self, wide: bool, a: Register) {
        self.two(Opcode::TEST, wide, a, a);
    }

    /// Compares two integers of a type.
    fn compare(&mut self, scalar: Scalar, a: Register, b: Register) {
        let (a, b) = (self.signed(scalar, Self::FIRST, a), self.signed(scalar, Self::COUNT, b));
        self.two(Opcode::CMP, Self::wide(scalar), a, b);
    }

    /// The condition under which a comparison of the integers `a` and `b` says
    /// that `op` holds, or for `Min` and `Max` that `a` comes out.
    fn condition(op: BinaryOp, scalar: Scalar) -> u32 {
        match (op, scalar.is_signed()) {
            (BinaryOp::Eq, _) => Condition::E,
            (BinaryOp::Ne, _) => Condition::NE,
            (BinaryOp::Le, true) => Condition::LE,
            (BinaryOp::Le, false) => Condition::BE,
            (BinaryOp::Max, true) => Condition::G,
            (BinaryOp::Max, false) => Condition::A,
            (_, true) => Condition::L,
            (_, false) => Condition::B,
        }
    }

    /// One if a condition holds, else zero.
    fn set(&mut self, condition: u32, to: Register) {
        self.one(Opcode::SET + condition, false, 0, to);
        self.two(Opcode::MOVZX_BYTE, false, to, to);
    }

    /// A move under a condition, of 64 bits.
    fn choose(&mut self, condition: u32, to: Register, from: Register) {
        self.two(Opcode::CMOV + condition, true, to, from);
    }

    /// A jump over the few instructions that follow, until `land`: under a
    /// condition, or always.
    fn skip(&mut self, condition: Option<u32>) -> usize {
        self.byte(condition.map_or(Opcode::SKIP, |condition| Opcode::SKIP_IF + condition as u8));
        self.byte(0);
        self.code.len()
    }

    /// Ends what a `skip` jumps over.
    fn land(&mut self, skip: usize) {
        let distance = self.code.len() - skip;
        self.broken |= distance > i8::MAX as usize;
        self.code[skip - 1] = distance as u8;
    }

    /// A jump under a condition.
    fn jump_if(&mut self, condition: u32, to: Label) {
        self.byte(0x0F);
        self.byte((Opcode::JUMP_IF + condition) as u8);
        self.jumps.push(Jump { at: self.code.len(), to });
        self.long(0);
    }

    /// The instruction that loads or stores a scalar, and whether it is one of
    /// 64 bits.
    fn transfer(scalar: Scalar, load: bool) -> (u32, bool) {
        let op = match (scalar.is_float(), scalar.bytes(), load) {
            (true, _, true) => Opcode::MOVS | Self::double(scalar),
            (true, _, false) => Opcode::MOVS_STORE | Self::double(scalar),
            (false, 1, true) => Opcode::MOVZX_BYTE,
            (false, 2, true) => Opcode::MOVZX_SHORT,
            (false, _, true) => Opcode::MOV,
            (false, 1, false) => Opcode::MOV_STORE_BYTE,
            (false, 2, false) => Opcode::MOV_STORE_SHORT,
            (false, _, false) => Opcode::MOV_STORE,
        };
        (op, !scalar.is_float() && Self::wide(scalar))
    }

    /// Where a place is. Strides and offsets that an instruction has no room
    /// for are computed in `FIRST`.
    fn element(&mut self, place: Place) -> Address {
        let shift = matches!(place.stride, 1 | 2 | 4 | 8).then(|| place.stride.trailing_zeros());
        match (shift, i32::try_from(place.offset)) {
            (Some(shift), Ok(offset)) => Address { base: place.base, index: Some((place.index, shift)), offset },
            (_, offset) => {
                // (Both are below 2^32: the product is right in 64 bits.)
                self.immediate(Self::FIRST, place.stride as u64);
                self.two(Opcode::IMUL, true, Self::FIRST, place.index);
                if offset.is_err() {
                    // (Sums of 64 bits wrap to the same address.)
                    self.immediate(Self::SECOND, place.offset as u64);
                    self.two(Opcode::ADD, true, Self::FIRST, Self::SECOND);
                }
                Address { base: place.base, index: Some((Self::FIRST, 0)), offset: offset.unwrap_or(0) }
            }
        }
    }

    /// A load or store of a scalar.
    fn access(&mut self, (op, wide): (u32, bool), register: Register, address: Address) {
        self.memory(op, wide, register, address);
    }

    /// A load or store of 8 bytes of the frame.
    fn frame(&mut self, load: bool, float: bool, register: Register, offset: u32) {
        let transfer = Self::transfer(if float { Scalar::F64 } else { Scalar::U64 }, load);
        self.access(transfer, register, Address { base: Self::STACK, index: None, offset: offset as i32 });
    }

    /// Makes room for the frame, and fills what is fixed in it.
    fn enter(&mut self, arrays: u32, array_bytes: u32) {
        // The stack grows by pages that the system notices when they are touched
        // in order, and ends with a page that stops what goes too far.
        let (pages, rest) = (self.bytes / Self::PAGE, self.bytes % Self::PAGE);
        let top = Address { base: Self::STACK, index: None, offset: 0 };
        if pages > 0 {
            self.immediate(Self::FIRST, pages as u64);
            let again = self.code.len();
            self.number(Opcode::SUB_NUMBER, true, Self::STACK, Self::PAGE as i32);
            self.memory(Opcode::MOV_STORE, true, Self::FIRST, top);
            self.number(Opcode::SUB_NUMBER, false, Self::FIRST, 1);
            self.back(Condition::NE, again);
        }
        if rest > 0 {
            self.number(Opcode::SUB_NUMBER, true, Self::STACK, rest as i32);
        }

        // The inputs arrive in registers, as numbers of 32 bits. Windows has the
        // last one on the stack: above the address to return to, and above the
        // room of four registers that a caller leaves there.
        let inputs: &[u8] = if WINDOWS { &[2, 8, 9] } else { &[6, 2, 1, 8] };
        for (number, input) in inputs.iter().enumerate() {
            self.memory(Opcode::MOV_STORE, false, Register(*input), Address { offset: 4 * number as i32, ..top });
        }
        if WINDOWS {
            self.memory(Opcode::MOV, false, Self::FIRST, Address { offset: self.bytes as i32 + 40, ..top });
            self.memory(Opcode::MOV_STORE, false, Self::FIRST, Address { offset: 12, ..top });
        }
        for (register, float, offset) in self.saved.clone() {
            self.save(false, float, register, offset);
        }
        if WINDOWS {
            // (The first argument arrives in `rcx`.)
            self.two(Opcode::MOV, true, Self::ARGUMENTS, Self::COUNT);
        }
        if array_bytes > 0 {
            // Arrays start as zeros, as the interpreter has them.
            self.memory(Opcode::LEA, true, Self::SECOND, Address { offset: arrays as i32, ..top });
            self.immediate(Self::COUNT, array_bytes as u64 / 8);
            self.immediate(Self::FIRST, 0);
            let again = self.code.len();
            self.memory(Opcode::MOV_STORE, true, Self::FIRST, Address { base: Self::SECOND, index: None, offset: 0 });
            self.number(Opcode::ADD_NUMBER, true, Self::SECOND, 8);
            self.number(Opcode::SUB_NUMBER, false, Self::COUNT, 1);
            self.back(Condition::NE, again);
        }
    }

    /// A jump back to an instruction that is near, under a condition.
    fn back(&mut self, condition: u32, to: usize) {
        self.byte(Opcode::SKIP_IF + condition as u8);
        let distance = to as i64 - (self.code.len() as i64 + 1);
        self.broken |= distance < i8::MIN as i64;
        self.byte(distance as u8);
    }

    /// Saves a register that the caller relies on, or brings it back. Those for
    /// floats are saved whole.
    fn save(&mut self, load: bool, float: bool, register: Register, offset: u32) {
        match (float, load) {
            (false, _) => self.frame(load, false, register, offset),
            (true, load) => {
                let op = if load { Opcode::MOVUPS } else { Opcode::MOVUPS_STORE };
                self.memory(op, false, register, Address { base: Self::STACK, index: None, offset: offset as i32 });
            }
        }
    }

    fn binary_float(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let double = Self::double(scalar);
        let compare = Opcode::UCOMIS | if scalar == Scalar::F64 { Opcode::SHORT } else { 0 };
        let op = match op {
            BinaryOp::Add => Opcode::ADDS,
            BinaryOp::Sub => Opcode::SUBS,
            BinaryOp::Mul => Opcode::MULS,
            BinaryOp::Div => Opcode::DIVS,
            BinaryOp::Min | BinaryOp::Max => {
                // `b` if it is less (or more) than `a`, else `a`: also if `b` is
                // a NaN. If `a` is one, `b` comes out.
                self.copy(scalar, to, b);
                self.two(if op == BinaryOp::Min { Opcode::MINS } else { Opcode::MAXS } | double, false, to, a);
                self.two(compare, false, a, a);
                let number = self.skip(Some(Condition::NP));
                self.copy(scalar, to, b);
                return self.land(number);
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                // Equal floats compare as equal and without a NaN: two flags.
                self.two(compare, false, a, b);
                let (first, second, both) = match op {
                    BinaryOp::Eq => (Condition::NP, Condition::E, Opcode::AND_BYTE),
                    _ => (Condition::P, Condition::NE, Opcode::OR_BYTE),
                };
                self.one(Opcode::SET + first, false, 0, to);
                self.one(Opcode::SET + second, false, 0, Self::FIRST);
                self.two(both, false, to, Self::FIRST);
                return self.two(Opcode::MOVZX_BYTE, false, to, to);
            }
            _ => {
                // `a < b` is `b > a`, which a NaN does not look like.
                self.two(compare, false, b, a);
                return self.set(if op == BinaryOp::Lt { Condition::A } else { Condition::AE }, to);
            }
        };
        self.copy(scalar, to, a);
        self.two(op | double, false, to, b);
    }

    /// The largest (and then the least) number of a small integer with a sign if
    /// a number of 32 bits is outside of its range.
    fn clamp(&mut self, scalar: Scalar, to: Register) {
        let most = scalar.mask() >> 1;
        self.immediate(Self::FIRST, most);
        self.two(Opcode::CMP, false, to, Self::FIRST);
        self.choose(Condition::G, to, Self::FIRST);
        self.immediate(Self::FIRST, !most & u32::MAX as u64);
        self.two(Opcode::CMP, false, to, Self::FIRST);
        self.choose(Condition::L, to, Self::FIRST);
        self.wrap(scalar, to);
    }

    /// A float as an integer of 32 or 64 bits with a sign, towards zero. Numbers
    /// that are too large give the largest integer, and a NaN gives zero.
    fn truncate(&mut self, from: Scalar, wide: bool, to: Register, a: Register) {
        let compare = Opcode::UCOMIS | if from == Scalar::F64 { Opcode::SHORT } else { 0 };
        // What does not fit gives the least integer, which is right for numbers
        // that are too small.
        self.two(Opcode::CVTTS2SI | Self::double(from), wide, to, a);
        self.constant(from, Self::FLOAT, Self::power(from, if wide { 63 } else { 31 }));
        self.two(compare, false, a, Self::FLOAT);
        self.immediate(Self::FIRST, if wide { i64::MAX as u64 } else { i32::MAX as u64 });
        self.choose(Condition::AE, to, Self::FIRST);
        self.immediate(Self::FIRST, 0);
        self.two(compare, false, a, a);
        self.choose(Condition::P, to, Self::FIRST);
    }

    /// The bits of two to a power, as a float of a type.
    fn power(scalar: Scalar, power: i32) -> u64 {
        match scalar {
            Scalar::F32 => 2f32.powi(power).to_bits() as u64,
            _ => 2f64.powi(power).to_bits(),
        }
    }
}

impl<const WINDOWS: bool> Machine for X86_64<WINDOWS> {
    // `rsi`, which a function may change where Windows is not, and then those
    // that it saves: `rbx`, `rbp`, `r12` to `r15`.
    const INTEGERS: &'static [Register] =
        &[Register(6), Register(3), Register(5), Register(12), Register(13), Register(14), Register(15)];
    // Windows lets a function change the registers up to 5 only.
    const FLOATS: &'static [Register] = &[
        Register(5),
        Register(6),
        Register(7),
        Register(8),
        Register(9),
        Register(10),
        Register(11),
        Register(12),
        Register(13),
        Register(14),
        Register(15),
    ];
    const INTEGER_SCRATCH: [Register; 4] = [Register(8), Register(9), Register(10), Register(11)];
    const FLOAT_SCRATCH: [Register; 3] = [Register(2), Register(3), Register(4)];

    fn supported() -> Result<()> {
        match std::arch::is_x86_feature_detected!("sse4.1") && std::arch::is_x86_feature_detected!("popcnt") {
            true => Ok(()),
            false => Err(Error::Unavailable("machine code needs a processor with SSE4.1 and POPCNT".to_owned())),
        }
    }

    fn new(frame: &Frame, _far: bool) -> Self {
        // A function saves `rbx`, `rbp` and `r12` to `r15`. Windows adds `rsi`,
        // `rdi` (which holds the arguments here) and the registers for floats
        // from 6 on.
        let kept = |register: &&Register| matches!(register.0, 3 | 5 | 12..) || WINDOWS;
        let arguments = WINDOWS.then_some(Self::ARGUMENTS);
        let integers = frame.integers.iter().filter(kept).copied().chain(arguments);
        let floats = frame.floats.iter().filter(|register| WINDOWS && register.0 >= 6);
        let mut offset = Self::INPUTS;
        let mut saved = Vec::new();
        for (register, float) in
            integers.map(|register| (register, false)).chain(floats.map(|register| (*register, true)))
        {
            saved.push((register, float, offset));
            offset += if float { 16 } else { 8 };
        }
        let first = (offset + 8 * frame.slots).next_multiple_of(16);
        let arrays = frame.arrays.iter().map(|start| first + start).collect();
        // The stack pointer is 8 bytes off a multiple of 16 when a function
        // starts, and at one from here on.
        let bytes = first + frame.array_bytes + 8;
        let mut machine = Self {
            code: Vec::new(),
            labels: Vec::new(),
            jumps: Vec::new(),
            broken: false,
            bytes,
            slots: offset,
            arrays,
            saved,
        };
        machine.enter(first, frame.array_bytes);
        machine
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        for (register, float, offset) in self.saved.clone() {
            self.save(true, float, register, offset);
        }
        self.one(Opcode::NUMBER, true, Opcode::ADD_NUMBER, Self::STACK);
        self.long(self.bytes);
        self.byte(Opcode::RET);

        for jump in &self.jumps {
            // (From the end of the instruction, which is the end of the distance.)
            let distance = (*self.labels.get(jump.to.0 as usize)?)? as i64 - (jump.at as i64 + 4);
            let distance = i32::try_from(distance).ok()?;
            self.code[jump.at..jump.at + 4].copy_from_slice(&distance.to_le_bytes());
        }
        (!self.broken).then_some(self.code)
    }

    fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    fn bind(&mut self, label: Label) {
        self.labels[label.0 as usize] = Some(self.code.len());
    }

    fn jump(&mut self, to: Label) {
        self.byte(Opcode::JUMP as u8);
        self.jumps.push(Jump { at: self.code.len(), to });
        self.long(0);
    }

    fn jump_unless(&mut self, condition: Register, to: Label) {
        self.test(false, condition);
        self.jump_if(Condition::E, to);
    }

    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label) {
        self.compare(scalar, counter, end);
        self.jump_if(Self::condition(BinaryOp::Lt, scalar), to);
    }

    fn increment(&mut self, scalar: Scalar, counter: Register) {
        self.number(Opcode::ADD_NUMBER, Self::wide(scalar), counter, 1);
        self.wrap(scalar, counter);
    }

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64) {
        if !scalar.is_float() {
            return self.immediate(to, bits);
        }
        match bits {
            0 => self.two(Opcode::XORPS, false, to, to),
            _ => {
                self.immediate(Self::FIRST, bits);
                self.bitcast(scalar.unsigned(), scalar, to, Self::FIRST);
            }
        }
    }

    fn copy(&mut self, scalar: Scalar, to: Register, from: Register) {
        match scalar.is_float() {
            true => self.two(Opcode::MOVAPS, false, to, from),
            false => self.two(Opcode::MOV, true, to, from),
        }
    }

    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register) {
        self.frame(false, scalar.is_float(), from, self.slots + 8 * slot);
    }

    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32) {
        self.frame(true, scalar.is_float(), to, self.slots + 8 * slot);
    }

    fn argument(&mut self, to: Register, slot: u32, shift: u32, bits: u32) {
        let address = match i32::try_from(8 * slot as u64) {
            Ok(offset) => Address { base: Self::ARGUMENTS, index: None, offset },
            Err(_) => {
                self.immediate(Self::FIRST, 8 * slot as u64);
                Address { base: Self::ARGUMENTS, index: Some((Self::FIRST, 0)), offset: 0 }
            }
        };
        self.memory(Opcode::MOV, true, to, address);
        // The bits are moved to the top, and from there to the bottom.
        if bits < u64::BITS {
            let above = u64::BITS - shift - bits;
            if above > 0 {
                self.one(Opcode::SHIFT_NUMBER, true, Opcode::SHL, to);
                self.byte(above as u8);
            }
            self.one(Opcode::SHIFT_NUMBER, true, Opcode::SHR, to);
            self.byte((u64::BITS - bits) as u8);
        }
    }

    fn input(&mut self, to: Register, input: u32) {
        self.memory(Opcode::MOV, false, to, Address { base: Self::STACK, index: None, offset: 4 * input as i32 });
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        let wide = Self::wide(scalar);
        if scalar.is_float() {
            return match op {
                UnaryOp::Neg | UnaryOp::Abs => {
                    // The sign is the highest bit.
                    let sign = 1u64 << (scalar.bits() - 1);
                    let (bits, combine) =
                        if op == UnaryOp::Neg { (sign, Opcode::XORPS) } else { (sign - 1, Opcode::ANDPS) };
                    self.constant(scalar, Self::FLOAT, bits);
                    self.copy(scalar, to, a);
                    self.two(combine, false, to, Self::FLOAT);
                }
                UnaryOp::Sqrt => self.two(Opcode::SQRTS | Self::double(scalar), false, to, a),
                _ => {
                    let way = match op {
                        UnaryOp::Floor => 1,
                        UnaryOp::Ceil => 2,
                        UnaryOp::Trunc => 3,
                        _ => 0,
                    };
                    self.two(Opcode::ROUNDS + (scalar == Scalar::F64) as u32, false, to, a);
                    // (Bit 3: the flag for results that are not exact stays.)
                    self.byte(way | 8);
                }
            };
        }
        match op {
            UnaryOp::Neg => {
                self.copy(scalar, to, a);
                self.one(Opcode::UNARY, wide, Opcode::NEG, to);
            }
            UnaryOp::Not if scalar == Scalar::Bool => {
                self.copy(scalar, to, a);
                self.number(Opcode::XOR_NUMBER, false, to, 1);
            }
            UnaryOp::Not => {
                self.copy(scalar, to, a);
                self.one(Opcode::UNARY, wide, Opcode::NOT, to);
            }
            UnaryOp::Abs => {
                let a = self.signed(scalar, Self::FIRST, a);
                self.two(Opcode::MOV, wide, to, a);
                // The other sign, if that is not less than zero.
                self.two(Opcode::MOV, wide, Self::FIRST, to);
                self.one(Opcode::UNARY, wide, Opcode::NEG, Self::FIRST);
                self.two(Opcode::CMOV + Condition::NS, wide, to, Self::FIRST);
            }
            UnaryOp::CountOnes => self.two(Opcode::POPCNT, true, to, a),
            UnaryOp::LeadingZeros => {
                // The highest one is at `width - 1 - zeros`. For zero, a number
                // stands in that gives the width.
                let width = scalar.bits();
                self.two(Opcode::BSR, wide, to, a);
                self.immediate(Self::FIRST, 2 * width as u64 - 1);
                self.two(Opcode::CMOV + Condition::E, false, to, Self::FIRST);
                self.number(Opcode::XOR_NUMBER, false, to, width as i32 - 1);
            }
            _ => {
                self.two(Opcode::BSF, wide, to, a);
                self.immediate(Self::FIRST, scalar.bits() as u64);
                self.two(Opcode::CMOV + Condition::E, false, to, Self::FIRST);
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
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let op = match op {
                    BinaryOp::Add => Opcode::ADD,
                    BinaryOp::Sub => Opcode::SUB,
                    BinaryOp::Mul => Opcode::IMUL,
                    BinaryOp::And => Opcode::AND,
                    BinaryOp::Or => Opcode::OR,
                    _ => Opcode::XOR,
                };
                self.copy(scalar, to, a);
                self.two(op, wide, to, b);
            }
            BinaryOp::Div | BinaryOp::Rem => {
                // The processor stops the program for a divisor of zero, and for
                // the least number divided by -1: both get their result without
                // a division. Zero is the result of the first, and the remainder
                // of the second.
                let b = self.signed(scalar, Self::COUNT, b);
                self.immediate(to, 0);
                self.test(wide, b);
                let zero = self.skip(Some(Condition::E));
                let mut least = None;
                if scalar.is_signed() {
                    self.number(Opcode::CMP_NUMBER, wide, b, -1);
                    let other = self.skip(Some(Condition::NE));
                    if op == BinaryOp::Div {
                        self.two(Opcode::MOV, wide, to, a);
                        self.one(Opcode::UNARY, wide, Opcode::NEG, to);
                    }
                    least = Some(self.skip(None));
                    self.land(other);
                }
                // The dividend is `SECOND` and `FIRST` together; the quotient
                // comes to `FIRST`, the remainder to `SECOND`.
                let a = self.signed(scalar, Self::FIRST, a);
                self.two(Opcode::MOV, wide, Self::FIRST, a);
                match scalar.is_signed() {
                    true => self.start(Opcode::CDQ, wide, Register(0), Register(0), Register(0)),
                    false => self.immediate(Self::SECOND, 0),
                }
                self.one(Opcode::UNARY, wide, if scalar.is_signed() { Opcode::IDIV } else { Opcode::DIV }, b);
                self.two(Opcode::MOV, wide, to, if op == BinaryOp::Div { Self::FIRST } else { Self::SECOND });
                self.land(zero);
                least.into_iter().for_each(|least| self.land(least));
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                self.distance(scalar, b);
                let a = self.signed(scalar, to, a);
                self.two(Opcode::MOV, wide, to, a);
                let shift = match (op, scalar.is_signed()) {
                    (BinaryOp::Shl, _) => Opcode::SHL,
                    (_, true) => Opcode::SAR,
                    (_, false) => Opcode::SHR,
                };
                self.one(Opcode::SHIFT, wide, shift, to);
            }
            BinaryOp::Min | BinaryOp::Max => {
                self.compare(scalar, a, b);
                self.copy(scalar, to, b);
                self.choose(Self::condition(op, scalar), to, a);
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
        self.copy(scalar, to, b);
        self.test(false, condition);
        match scalar.is_float() {
            // Registers for floats have no move under a condition.
            true => {
                let other = self.skip(Some(Condition::E));
                self.copy(scalar, to, a);
                self.land(other);
            }
            false => self.choose(Condition::NE, to, a),
        }
    }

    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float()) {
            (true, true) if from != scalar => self.two(Opcode::CVTS2S | Self::double(from), false, to, a),
            (true, true) => self.copy(scalar, to, a),
            (false, true) if from != Scalar::U64 => {
                // Every other integer is one of 64 bits with a sign.
                let (a, wide) = match from.is_signed() {
                    true => (self.signed(from, Self::FIRST, a), Self::wide(from)),
                    false => (a, true),
                };
                self.two(Opcode::CVTSI2S | Self::double(scalar), wide, to, a);
            }
            (false, true) => {
                // A number from 2^63 on is halved, with its lowest bit kept in
                // the one above so that the result is rounded as the whole
                // number would be, and doubled as a float.
                self.two(Opcode::MOV, true, Self::FIRST, a);
                self.test(true, a);
                let small = self.skip(Some(Condition::NS));
                self.one(Opcode::SHIFT_NUMBER, true, Opcode::SHR, Self::FIRST);
                self.byte(1);
                self.two(Opcode::MOV, true, Self::SECOND, a);
                self.number(Opcode::AND_NUMBER, false, Self::SECOND, 1);
                self.two(Opcode::OR, true, Self::FIRST, Self::SECOND);
                self.land(small);
                self.two(Opcode::CVTSI2S | Self::double(scalar), true, to, Self::FIRST);
                self.test(true, a);
                let small = self.skip(Some(Condition::NS));
                self.two(Opcode::ADDS | Self::double(scalar), false, to, to);
                self.land(small);
            }
            (true, false) if scalar == Scalar::U64 => {
                let (double, compare) =
                    (Self::double(from), Opcode::UCOMIS | if from == Scalar::F64 { Opcode::SHORT } else { 0 });
                // Below 2^63 the number is converted as it is, and from there on
                // as what is above 2^63: the first gives the least integer then,
                // which has just the bit that the second lacks.
                self.two(Opcode::CVTTS2SI | double, true, to, a);
                self.constant(from, Self::FLOAT, Self::power(from, 63));
                self.copy(from, Self::OTHER, a);
                self.two(Opcode::SUBS | double, false, Self::OTHER, Self::FLOAT);
                self.two(Opcode::CVTTS2SI | double, true, Self::SECOND, Self::OTHER);
                self.two(Opcode::MOV, true, Self::COUNT, to);
                self.one(Opcode::SHIFT_NUMBER, true, Opcode::SAR, Self::COUNT);
                self.byte(63);
                self.two(Opcode::AND, true, Self::SECOND, Self::COUNT);
                self.two(Opcode::OR, true, to, Self::SECOND);
                // From 2^64 on every bit is set, and below zero and for a NaN
                // none is.
                self.constant(from, Self::FLOAT, Self::power(from, 64));
                self.two(compare, false, a, Self::FLOAT);
                self.immediate(Self::FIRST, u64::MAX);
                self.choose(Condition::AE, to, Self::FIRST);
                self.constant(from, Self::FLOAT, 0);
                self.immediate(Self::FIRST, 0);
                self.two(compare, false, a, Self::FLOAT);
                self.choose(Condition::B, to, Self::FIRST);
            }
            (true, false) if scalar.is_signed() => {
                self.truncate(from, Self::wide(scalar), to, a);
                if Self::narrow(scalar).is_some() {
                    self.clamp(scalar, to);
                }
            }
            (true, false) => {
                // Without a sign and below 64 bits: every number of the type is
                // an integer of 64 bits with a sign.
                self.truncate(from, true, to, a);
                self.immediate(Self::FIRST, 0);
                self.test(true, to);
                self.choose(Condition::S, to, Self::FIRST);
                self.immediate(Self::FIRST, scalar.mask());
                self.two(Opcode::CMP, true, to, Self::FIRST);
                self.choose(Condition::A, to, Self::FIRST);
            }
            (false, false) if from.is_signed() && scalar.bits() > from.bits() => {
                let op = match from.bits() {
                    8 => Opcode::MOVSX_BYTE,
                    16 => Opcode::MOVSX_SHORT,
                    _ => Opcode::MOVSXD,
                };
                self.two(op, Self::wide(scalar), to, a);
                self.wrap(scalar, to);
            }
            (false, false) if scalar.bits() < from.bits() => match scalar.bits() {
                8 => self.two(Opcode::MOVZX_BYTE, false, to, a),
                16 => self.two(Opcode::MOVZX_SHORT, false, to, a),
                _ => self.two(Opcode::MOV, false, to, a),
            },
            (false, false) => self.copy(scalar, to, a),
        }
    }

    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        let wide = scalar.bytes() == 8;
        match (from.is_float(), scalar.is_float()) {
            // (This instruction names the register for floats first.)
            (true, false) => self.two(Opcode::MOVD_TO_INTEGER, wide, a, to),
            (false, true) => self.two(Opcode::MOVD_FROM_INTEGER, wide, to, a),
            _ => self.copy(scalar, to, a),
        }
    }

    fn load(&mut self, scalar: Scalar, to: Register, place: Place) {
        let address = self.element(place);
        self.access(Self::transfer(scalar, true), to, address);
    }

    fn store(&mut self, scalar: Scalar, place: Place, value: Register) {
        let address = self.element(place);
        self.access(Self::transfer(scalar, false), value, address);
    }

    fn address(&mut self, to: Register, place: Place) {
        let address = self.element(place);
        self.memory(Opcode::LEA, true, to, address);
    }

    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register) {
        let (offset, shift) = (self.arrays[array as usize] as i32, scalar.bytes().trailing_zeros());
        self.access(
            Self::transfer(scalar, true),
            to,
            Address { base: Self::STACK, index: Some((index, shift)), offset },
        );
    }

    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register) {
        let (offset, shift) = (self.arrays[array as usize] as i32, scalar.bytes().trailing_zeros());
        self.access(
            Self::transfer(scalar, false),
            value,
            Address { base: Self::STACK, index: Some((index, shift)), offset },
        );
    }

    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register) {
        let wide = Self::wide(scalar);
        let place = Address { base: address, index: None, offset: 0 };
        if matches!(op, AtomicOp::Add | AtomicOp::Exchange) {
            // One instruction leaves the old value in the register.
            self.two(Opcode::MOV, wide, to, value);
            if op == AtomicOp::Add {
                self.byte(Opcode::LOCK);
            }
            return self.memory(if op == AtomicOp::Add { Opcode::XADD } else { Opcode::XCHG }, wide, to, place);
        }
        // The new value is stored if no other thread came between; else `FIRST`
        // has what that one left, and everything is done again.
        self.memory(Opcode::MOV, wide, Self::FIRST, place);
        let again = self.code.len();
        match op {
            AtomicOp::Min | AtomicOp::Max => {
                let op = if op == AtomicOp::Min { BinaryOp::Min } else { BinaryOp::Max };
                self.two(Opcode::MOV, wide, Self::SECOND, value);
                self.two(Opcode::CMP, wide, Self::FIRST, value);
                self.two(Opcode::CMOV + Self::condition(op, scalar), wide, Self::SECOND, Self::FIRST);
            }
            _ => {
                let op = match op {
                    AtomicOp::And => Opcode::AND,
                    AtomicOp::Or => Opcode::OR,
                    _ => Opcode::XOR,
                };
                self.two(Opcode::MOV, wide, Self::SECOND, Self::FIRST);
                self.two(op, wide, Self::SECOND, value);
            }
        }
        self.byte(Opcode::LOCK);
        self.memory(Opcode::CMPXCHG, wide, Self::SECOND, place);
        self.back(Condition::NE, again);
        self.two(Opcode::MOV, wide, to, Self::FIRST);
    }

    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register) {
        let wide = Self::wide(scalar);
        // `FIRST` holds what is expected, and then what was there.
        self.two(Opcode::MOV, wide, Self::FIRST, expected);
        self.byte(Opcode::LOCK);
        self.memory(Opcode::CMPXCHG, wide, new, Address { base: address, index: None, offset: 0 });
        self.two(Opcode::MOV, wide, to, Self::FIRST);
    }
}

/// The calling convention of Windows, on systems that have the other one: there
/// a program can call both, and nothing else here runs what `WINDOWS` writes.
#[cfg(all(test, not(windows)))]
mod tests {
    use super::X86_64;
    use crate::compile::interpreter;
    use crate::compile::jit::Code;
    use crate::ir::{Axis, BinaryOp, Builder, Kernel, Operation, Parameter, Scalar, Target, Value};
    use std::arch::asm;

    /// A function as [`crate::compile::RowFunction`], for the convention of
    /// Windows.
    type WindowsFunction = unsafe extern "win64" fn(arguments: *const u64, start: u32, end: u32, y: u32, z: u32);

    /// How many numbers of each kind the kernel needs at once: more than there
    /// are registers, so that every register is used and saved.
    const MANY: u32 = 24;
    const INVOCATIONS: u32 = 6;

    /// A kernel that uses every register, everything that it is called with, and
    /// a frame of more than a page.
    fn kernel() -> Kernel {
        let mut kernel = Builder::record(|| {
            let buffer =
                |writable| Builder::with(|builder| builder.parameter(Parameter::Buffer { stride: 8, writable }));
            let (x, out) = (buffer(false), buffer(true));
            let array = Builder::with(|builder| builder.array(Scalar::U64, 1000));
            let compute = |operation| Builder::with(|builder| builder.compute(operation));
            let constant = |scalar, bits| Builder::with(|builder| builder.constant(scalar, bits));
            let binary = |op, a, b| Builder::with(|builder| builder.binary(op, a, b));
            let cast = |a, to| Builder::with(|builder| builder.cast(a, to));
            let (i, y, z) =
                (compute(Operation::Id(Axis::X)), compute(Operation::Id(Axis::Y)), compute(Operation::Id(Axis::Z)));
            let rows = binary(BinaryOp::Mul, binary(BinaryOp::Add, y, z), constant(Scalar::U32, 1000));
            let place = binary(BinaryOp::Add, rows, i);
            let wide = cast(place, Scalar::U64);
            let (mut integers, mut floats): (Vec<Value>, Vec<Value>) = (Vec::new(), Vec::new());
            for number in 0..MANY as u64 {
                let index = constant(Scalar::U32, number);
                let loaded = Builder::with(|builder| builder.load(x, index, 0, Scalar::U64));
                let integer = binary(BinaryOp::Add, loaded, wide);
                integers.push(integer);
                floats.push(cast(cast(integer, Scalar::U16), Scalar::F64));
            }
            let (mut sum, mut total) = (integers[0], floats[0]);
            for number in 1..MANY as usize {
                sum = binary(BinaryOp::Add, binary(BinaryOp::Mul, sum, constant(Scalar::U64, 31)), integers[number]);
                total = binary(BinaryOp::Add, total, floats[number]);
            }
            let last = constant(Scalar::U32, 999);
            Builder::with(|builder| builder.store_element(array, last, sum));
            let stored = Builder::with(|builder| builder.load_element(array, last));
            let bits = Builder::with(|builder| builder.bitcast(total, Scalar::U64));
            let result = binary(BinaryOp::Xor, stored, bits);
            Builder::with(|builder| builder.store(out, place, 0, result));
        });
        kernel.lower(&Target::processor());
        kernel
    }

    /// The arguments of the kernel, with their buffers.
    fn arguments() -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let mut x: Vec<u64> = (0..MANY as u64).map(|number| number.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let mut out = vec![0u64; 3000];
        let slots = vec![
            INVOCATIONS as u64 | 2 << 32,
            2,
            0,
            0,
            x.as_mut_ptr() as u64,
            MANY as u64,
            out.as_mut_ptr() as u64,
            3000,
        ];
        (slots, x, out)
    }

    /// What the interpreter leaves in the buffer that the kernel writes.
    fn expected(kernel: &Kernel) -> Vec<u64> {
        let (slots, _x, out) = arguments();
        let program = interpreter::Program::new(kernel).expect("the interpreter takes every kernel");
        for (y, z) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            // SAFETY: the slots are those of the kernel, with memory that lives
            // until the end of this function.
            unsafe { program.run(slots.as_ptr(), 0, INVOCATIONS, y, z) }.expect("the interpreter runs");
        }
        out
    }

    #[test]
    fn code_for_windows_takes_its_arguments_as_windows_passes_them() {
        let kernel = kernel();
        let code = Code::with::<X86_64<true>>(&kernel).expect("the kernel becomes machine code");
        // SAFETY: the code was written for this convention.
        let function = unsafe { std::mem::transmute::<*const u8, WindowsFunction>(code.memory().address()) };
        let (slots, _x, out) = arguments();
        for (y, z) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            // SAFETY: as in `expected`.
            unsafe { function(slots.as_ptr(), 0, INVOCATIONS, y, z) };
        }
        assert!(out.iter().any(|result| *result != 0));
        assert_eq!(out, expected(&kernel));
    }

    #[test]
    fn code_for_windows_keeps_the_registers_that_windows_keeps() {
        let kernel = kernel();
        let code = Code::with::<X86_64<true>>(&kernel).expect("the kernel becomes machine code");
        let (slots, _x, out) = arguments();
        let changed: u64;
        // Every register that a function of Windows has to keep gets a number of
        // its own before the call, and is compared with it after.
        macro_rules! floats {
            ($($register:literal)*) => {
                concat!($(
                    "mov r11, 0x5a5a5a5a5a5a5a00 + ", $register, "\n",
                    "movq xmm", $register, ", r11\n",
                    "punpcklqdq xmm", $register, ", xmm", $register, "\n",
                )*)
            };
        }
        macro_rules! kept_floats {
            ($($register:literal)*) => {
                concat!($(
                    "mov r11, 0x5a5a5a5a5a5a5a00 + ", $register, "\n",
                    "movq r10, xmm", $register, "\n",
                    "cmp r10, r11\n", "setne r10b\n", "or al, r10b\n",
                    "psrldq xmm", $register, ", 8\n",
                    "movq r10, xmm", $register, "\n",
                    "cmp r10, r11\n", "setne r10b\n", "or al, r10b\n",
                )*)
            };
        }
        macro_rules! kept {
            ($($register:literal $number:literal)*) => {
                concat!($("mov r11, ", $number, "\n", "cmp ", $register, ", r11\n", "setne r10b\n", "or al, r10b\n",)*)
            };
        }
        // SAFETY: the call follows the convention of Windows: four arguments in
        // registers, the fifth above the room for four that the caller leaves,
        // and a stack pointer at a multiple of 16. `rbx` and `rbp` are put back
        // by hand; the compiler knows of everything else that changes.
        unsafe {
            asm!(
                "push rbx",
                "push rbp",
                "sub rsp, 48",
                "mov dword ptr [rsp + 32], 1",
                "mov rbx, 0x1b1b1b1b1b1b1b1b",
                "mov rbp, 0x2b2b2b2b2b2b2b2b",
                "mov rsi, 0x3b3b3b3b3b3b3b3b",
                "mov rdi, 0x4b4b4b4b4b4b4b4b",
                "mov r12, 0x5b5b5b5b5b5b5b5b",
                "mov r13, 0x6b6b6b6b6b6b6b6b",
                "mov r14, 0x7b7b7b7b7b7b7b7b",
                "mov r15, 0x8b8b8b8b8b8b8b8b",
                floats!("6" "7" "8" "9" "10" "11" "12" "13" "14" "15"),
                "call rax",
                "xor eax, eax",
                kept!("rbx" "0x1b1b1b1b1b1b1b1b" "rbp" "0x2b2b2b2b2b2b2b2b" "rsi" "0x3b3b3b3b3b3b3b3b" "rdi" "0x4b4b4b4b4b4b4b4b"),
                kept!("r12" "0x5b5b5b5b5b5b5b5b" "r13" "0x6b6b6b6b6b6b6b6b" "r14" "0x7b7b7b7b7b7b7b7b" "r15" "0x8b8b8b8b8b8b8b8b"),
                kept_floats!("6" "7" "8" "9" "10" "11" "12" "13" "14" "15"),
                "add rsp, 48",
                "pop rbp",
                "pop rbx",
                inout("rax") code.memory().address() => changed,
                in("rcx") slots.as_ptr(),
                in("rdx") 0u32,
                in("r8") INVOCATIONS,
                in("r9") 1u32,
                out("r12") _,
                out("r13") _,
                out("r14") _,
                out("r15") _,
                clobber_abi("sysv64"),
            );
        }
        assert_eq!(changed, 0, "a register that Windows keeps was changed");
        // The call was the one for y and z of 1.
        let expected = expected(&kernel);
        assert_eq!(out[2000..2000 + INVOCATIONS as usize], expected[2000..2000 + INVOCATIONS as usize]);
    }
}
