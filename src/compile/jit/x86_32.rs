use super::helper::Helper;
use super::{Frame, Label, Machine, Place, Register, Wides};
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, BinaryOp, Scalar, UnaryOp};

/// The instructions that [`X86_32`] writes: the last byte of the opcode, with
/// what comes before it in the bits above. Registers, addresses and numbers
/// follow in bytes of their own.
struct Opcode;

impl Opcode {
    /// The opcode comes after the byte `0F`, or after `0F 3A`.
    const ESCAPE: u32 = 1 << 8;
    const ESCAPE_NUMBER: u32 = 3 << 8;
    /// The byte before everything else, which chooses `f32` or `f64` for
    /// instructions of floats, and 16 bits for those of integers.
    const SINGLE: u32 = 0xF3 << 16;
    const DOUBLE: u32 = 0xF2 << 16;
    const SHORT: u32 = 0x66 << 16;

    /// A register from an operand, and an operand from a register.
    const MOV: u32 = 0x8B;
    const MOV_STORE: u32 = 0x89;
    const MOV_STORE_BYTE: u32 = 0x88;
    const MOV_STORE_SHORT: u32 = 0x89 | Self::SHORT;
    /// A number into a register, whose number is added to the opcode, and into an
    /// operand.
    const MOV_NUMBER: u8 = 0xB8;
    const MOV_NUMBER_STORE: u32 = 0xC7;
    /// A small operand with zeros above (`MOVZX`), or with its sign (`MOVSX`).
    const MOVZX_BYTE: u32 = Self::ESCAPE | 0xB6;
    const MOVZX_SHORT: u32 = Self::ESCAPE | 0xB7;
    const MOVSX_BYTE: u32 = Self::ESCAPE | 0xBE;
    const MOVSX_SHORT: u32 = Self::ESCAPE | 0xBF;
    /// The operations `ADD` to `CMP`: of a register and an operand when the number
    /// of the operation goes to bit 3, and of an operand and a number of 32 bits,
    /// or of 8 bits with a sign, when it goes in the place of the register.
    const OPERATION: u32 = 0x03;
    const NUMBER: u32 = 0x81;
    const NUMBER_BYTE: u32 = 0x83;
    const ADD: u8 = 0;
    const OR: u8 = 1;
    /// With what the last addition or subtraction carried.
    const ADC: u8 = 2;
    const SBB: u8 = 3;
    const AND: u8 = 4;
    const SUB: u8 = 5;
    const XOR: u8 = 6;
    const CMP: u8 = 7;
    const AND_BYTE: u32 = 0x22;
    const OR_BYTE: u32 = 0x0A;
    const TEST: u32 = 0x85;
    const IMUL: u32 = Self::ESCAPE | 0xAF;
    /// The product of an operand and a number of 32 bits that follows.
    const IMUL_NUMBER: u32 = 0x69;
    /// An operation on one operand, chosen in the place of the register. `MUL` and
    /// the divisions work on `SECOND` and `FIRST` together.
    const UNARY: u32 = 0xF7;
    const NOT: u8 = 2;
    const NEG: u8 = 3;
    const MUL: u8 = 4;
    const DIV: u8 = 6;
    const IDIV: u8 = 7;
    /// A shift by the low byte of `COUNT`, or by a number that follows.
    const SHIFT: u32 = 0xD3;
    const SHIFT_NUMBER: u32 = 0xC1;
    const SHL: u8 = 4;
    const SHR: u8 = 5;
    const SAR: u8 = 7;
    /// Shifts an operand to the right by `COUNT`, and fills it from a register.
    const SHRD: u32 = Self::ESCAPE | 0xAD;
    /// Fills `SECOND` with the sign of `FIRST`.
    const CDQ: u8 = 0x99;
    /// One or zero in a byte (`SET`), a move (`CMOV`) and a jump under a
    /// condition, which is added to the opcode.
    const SET: u32 = Self::ESCAPE | 0x90;
    const CMOV: u32 = Self::ESCAPE | 0x40;
    const JUMP_IF: u8 = 0x80;
    const JUMP: u8 = 0xE9;
    /// Jumps over at most 127 bytes.
    const SKIP_IF: u8 = 0x70;
    const SKIP: u8 = 0xEB;
    /// Calls the function at the address in an operand.
    const CALL: u32 = 0xFF;
    const CALL_NUMBER: u8 = 2;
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
    /// or else loads `FIRST` (`CMPXCHG`). `CMPXCHG8B` does this with `SECOND` and
    /// `FIRST` for what memory holds, and `COUNT` and `ebx` for what is stored.
    const XADD: u32 = Self::ESCAPE | 0xC1;
    const CMPXCHG: u32 = Self::ESCAPE | 0xB1;
    const CMPXCHG8B: u32 = Self::ESCAPE | 0xC7;
    const CMPXCHG8B_NUMBER: u8 = 1;
    const LOCK: u8 = 0xF0;
    const RET: u8 = 0xC3;

    /// Moves of one float, with `SINGLE` or `DOUBLE`, of a whole register, and of
    /// its low 64 bits.
    const MOVS: u32 = Self::ESCAPE | 0x10;
    const MOVS_STORE: u32 = Self::ESCAPE | 0x11;
    const MOVAPS: u32 = Self::ESCAPE | 0x28;
    const MOVQ: u32 = Self::SINGLE | Self::ESCAPE | 0x7E;
    const MOVQ_STORE: u32 = Self::SHORT | Self::ESCAPE | 0xD6;
    /// 32 bits from an integer with zeros above, and back; and the 32 bits that the
    /// number after the instruction names. (SSE4.1)
    const MOVD_FROM_INTEGER: u32 = Self::SHORT | Self::ESCAPE | 0x6E;
    const MOVD_TO_INTEGER: u32 = Self::SHORT | Self::ESCAPE | 0x7E;
    const PINSRD: u32 = Self::SHORT | Self::ESCAPE_NUMBER | 0x22;
    const PEXTRD: u32 = Self::SHORT | Self::ESCAPE_NUMBER | 0x16;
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
    /// Integers of 64 bits in registers for floats.
    const PADDQ: u32 = Self::SHORT | Self::ESCAPE | 0xD4;
    const PSUBQ: u32 = Self::SHORT | Self::ESCAPE | 0xFB;
    const PAND: u32 = Self::SHORT | Self::ESCAPE | 0xDB;
    const POR: u32 = Self::SHORT | Self::ESCAPE | 0xEB;
    const PXOR: u32 = Self::SHORT | Self::ESCAPE | 0xEF;
    const PSLLQ: u32 = Self::SHORT | Self::ESCAPE | 0xF3;
    const PSRLQ: u32 = Self::SHORT | Self::ESCAPE | 0xD3;
    /// Every bit, if both operands are one register.
    const PCMPEQD: u32 = Self::SHORT | Self::ESCAPE | 0x76;
    /// Shifts by a number that follows, of 32 and of 64 bits each. The way goes in
    /// the place of the register.
    const SHIFTS_LONG: u32 = Self::SHORT | Self::ESCAPE | 0x72;
    const SHIFTS_QUAD: u32 = Self::SHORT | Self::ESCAPE | 0x73;
    const SHIFTS_LEFT: u8 = 6;
    const SHIFTS_RIGHT: u8 = 2;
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
    const NS: u32 = 9;
    /// A NaN was compared (`P`), or none was (`NP`).
    const P: u32 = 10;
    const NP: u32 = 11;
    const L: u32 = 12;
    const GE: u32 = 13;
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
/// `base + (index << shift) + offset`, a sum that wraps.
#[derive(Clone, Copy, Debug)]
struct Address {
    base: Register,
    index: Option<(Register, u32)>,
    offset: i32,
}

impl Address {
    /// The place that is some bytes after this one.
    const fn after(self, bytes: i32) -> Self {
        Self { offset: self.offset.wrapping_add(bytes), ..self }
    }
}

/// What a [`Register`] stands for.
#[derive(Clone, Copy, Debug)]
enum Operand {
    Register(Register),
    Memory(Address),
    Number(u32),
}

/// Writes code for x86 with 32 bits, SSE4.1 and POPCNT, for the calling
/// convention of C, which systems agree on for what is used here.
///
/// There are few registers, and instructions take one operand from memory. So
/// only the registers 0 to 7 are those of the processor. From 8 on they are cells
/// of 8 bytes in the frame, for integers and floats alike: first those that values
/// pass through ([`X86_32::INTEGER_SCRATCH`], [`X86_32::FLOAT_SCRATCH`]), and then
/// the first slots. An integer that is a constant does not even reach its cell:
/// [`X86_32::numbers`] remembers it for the instruction that uses it.
///
/// Integers of 64 bits are in registers for floats, which add, shift and combine
/// them as a whole. Everything else is done with their halves.
///
/// `eax`, `ecx`, `edx`, `xmm0` and `xmm1` hold what a single step needs for itself
/// and nothing between steps. `esp` stays where it is after the start. The frame
/// is, from the stack pointer up: the argument of a [`Helper`] and its two numbers,
/// the cells, the slots, the registers that are saved, those that a helper may
/// change, the arrays.
#[derive(Debug)]
pub(super) struct X86_32 {
    code: Vec<u8>,
    /// Where each label stands, in bytes from the start.
    labels: Vec<Option<usize>>,
    jumps: Vec<Jump>,
    /// Whether a jump over a few instructions did not reach, which is a mistake
    /// of this machine: then there is no code.
    broken: bool,
    /// The size of the frame.
    bytes: u32,
    /// Where each array is, in bytes from the stack pointer.
    arrays: Vec<u32>,
    /// The registers that are saved, and where each is in the frame.
    saved: Vec<(Register, u32)>,
    /// The registers that hold values and that a helper may change, and where each
    /// is kept meanwhile.
    changed: Vec<(Register, u32)>,
    /// The constants that the scratch registers for integers stand for.
    numbers: [Option<u32>; 4],
}

impl X86_32 {
    /// For integers that a step needs for itself: `eax`, `edx` and `ecx`.
    const FIRST: Register = Register(0);
    const SECOND: Register = Register(2);
    /// Shifts take their distance from here.
    const COUNT: Register = Register(1);
    /// For floats that a step needs for itself.
    const FLOAT: Register = Register(0);
    const OTHER: Register = Register(1);
    const STACK: Register = Register(4);

    /// The registers from here on are cells, and from `SLOT` on slots.
    const CELL: u8 = 8;
    const SLOT: u8 = 16;
    /// Where the first cell is.
    const CELLS: i32 = 24;
    /// Two numbers of 64 bits that a step has for itself. They follow each other,
    /// as helpers expect.
    const LEFT: Address = Address { base: Self::STACK, index: None, offset: 8 };
    const RIGHT: Address = Self::LEFT.after(8);

    /// The stack is touched at least every so many bytes: the smallest page.
    const PAGE: u32 = 4096;

    fn byte(&mut self, byte: u8) {
        self.code.push(byte);
    }

    fn long(&mut self, number: u32) {
        self.code.extend(number.to_le_bytes());
    }

    const fn is_cell(register: Register) -> bool {
        register.0 >= Self::CELL
    }

    const fn cell(register: Register) -> Address {
        Address { base: Self::STACK, index: None, offset: Self::CELLS + 8 * (register.0 - Self::CELL) as i32 }
    }

    const fn slot(slot: u32) -> Address {
        Address { base: Self::STACK, index: None, offset: Self::CELLS + 8 * ((Self::SLOT - Self::CELL) as u32 + slot) as i32 }
    }

    /// What a register for integers stands for.
    fn operand(&self, register: Register) -> Operand {
        if !Self::is_cell(register) {
            return Operand::Register(register);
        }
        match self.numbers.get((register.0 - Self::CELL) as usize) {
            Some(Some(number)) => Operand::Number(*number),
            _ => Operand::Memory(Self::cell(register)),
        }
    }

    /// What a register for floats stands for.
    const fn float(register: Register) -> Operand {
        if Self::is_cell(register) { Operand::Memory(Self::cell(register)) } else { Operand::Register(register) }
    }

    /// An instruction with a register, or a number in its place, and an operand.
    fn with(&mut self, op: u32, register: u8, operand: Operand) {
        if op >> 16 != 0 {
            self.byte((op >> 16) as u8);
        }
        if op & Opcode::ESCAPE != 0 {
            self.byte(0x0F);
        }
        if op & Opcode::ESCAPE_NUMBER == Opcode::ESCAPE_NUMBER {
            self.byte(0x3A);
        }
        self.byte(op as u8);
        let register = register << 3;
        let address = match operand {
            Operand::Register(other) => return self.byte(0xC0 | register | other.0),
            Operand::Memory(address) => address,
            Operand::Number(_) => unreachable!("a number is no operand of this instruction"),
        };
        let base = address.base.0;
        // Without an offset, the base 5 would mean something else.
        let offset = match address.offset {
            0 if base != 5 => 0x00,
            -128..128 => 0x40,
            _ => 0x80,
        };
        match address.index {
            Some((index, shift)) => {
                self.byte(offset | register | 4);
                self.byte((shift as u8) << 6 | index.0 << 3 | base);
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

    /// An instruction that writes the low end of a register for floats, which is not
    /// its operand. It keeps the rest, and would wait for what computes that: so the
    /// register is set to zero first.
    fn with_fresh(&mut self, op: u32, to: Register, operand: Operand) {
        self.two(Opcode::XORPS, to, to);
        self.with(op, to.0, operand);
    }

    /// An instruction with two registers of the processor. Which of them is
    /// written depends on the opcode: mostly the first.
    fn two(&mut self, op: u32, register: Register, other: Register) {
        self.with(op, register.0, Operand::Register(other));
    }

    /// An instruction with a register of the processor and an operand in memory.
    fn memory(&mut self, op: u32, register: Register, address: Address) {
        self.with(op, register.0, Operand::Memory(address));
    }

    /// One of the operations `ADD` to `CMP`, of a register of the processor and an
    /// operand.
    fn combine(&mut self, operation: u8, register: Register, operand: Operand) {
        match operand {
            Operand::Number(number) => self.number(operation, Operand::Register(register), number),
            _ => self.with(Opcode::OPERATION | (operation as u32) << 3, register.0, operand),
        }
    }

    /// The same, of an operand and a number.
    fn number(&mut self, operation: u8, operand: Operand, number: u32) {
        match i8::try_from(number as i32) {
            Ok(small) => {
                self.with(Opcode::NUMBER_BYTE, operation, operand);
                self.byte(small as u8);
            }
            Err(_) => {
                self.with(Opcode::NUMBER, operation, operand);
                self.long(number);
            }
        }
    }

    /// Any number in a register of the processor. The flags stay as they are.
    fn immediate(&mut self, to: Register, value: u32) {
        self.byte(Opcode::MOV_NUMBER + to.0);
        self.long(value);
    }

    /// Brings an integer into a register of the processor. The flags stay as they
    /// are.
    fn bring(&mut self, to: Register, from: Register) {
        match self.operand(from) {
            Operand::Register(from) if from == to => {}
            Operand::Number(number) => self.immediate(to, number),
            operand => self.with(Opcode::MOV, to.0, operand),
        }
    }

    /// A register of the processor with an integer: its own, or `to`.
    fn hold(&mut self, to: Register, from: Register) -> Register {
        match Self::is_cell(from) {
            true => {
                self.bring(to, from);
                to
            }
            false => from,
        }
    }

    /// The register of the processor in which an integer is computed:
    /// [`X86_32::give`] brings it where it belongs.
    const fn work(to: Register) -> Register {
        if Self::is_cell(to) { Self::FIRST } else { to }
    }

    /// Ends the computation of an integer.
    fn give(&mut self, to: Register, from: Register) {
        if Self::is_cell(to) {
            if let Some(number) = self.numbers.get_mut((to.0 - Self::CELL) as usize) {
                *number = None;
            }
            self.memory(Opcode::MOV_STORE, from, Self::cell(to));
        } else if to != from {
            self.two(Opcode::MOV, to, from);
        }
    }

    /// As [`X86_32::bring`], for floats and integers of 64 bits.
    fn bring_float(&mut self, scalar: Scalar, to: Register, from: Register) {
        match Self::float(from) {
            Operand::Register(from) if from == to => {}
            Operand::Register(from) => self.two(Opcode::MOVAPS, to, from),
            operand => self.with(Self::move_float(scalar, true), to.0, operand),
        }
    }

    /// As [`X86_32::hold`], for floats and integers of 64 bits.
    fn hold_float(&mut self, scalar: Scalar, to: Register, from: Register) -> Register {
        match Self::is_cell(from) {
            true => {
                self.bring_float(scalar, to, from);
                to
            }
            false => from,
        }
    }

    /// As [`X86_32::work`], for floats and integers of 64 bits.
    const fn work_float(to: Register) -> Register {
        if Self::is_cell(to) { Self::FLOAT } else { to }
    }

    /// As [`X86_32::give`], for floats and integers of 64 bits.
    fn give_float(&mut self, scalar: Scalar, to: Register, from: Register) {
        match Self::float(to) {
            Operand::Register(to) if from == to => {}
            Operand::Register(to) => self.two(Opcode::MOVAPS, to, from),
            operand => self.with(Self::move_float(scalar, false), from.0, operand),
        }
    }

    /// The instruction that loads or stores a float or an integer of 64 bits.
    const fn move_float(scalar: Scalar, load: bool) -> u32 {
        match (scalar.bytes(), load) {
            (4, true) => Opcode::MOVS | Opcode::SINGLE,
            (4, false) => Opcode::MOVS_STORE | Opcode::SINGLE,
            (_, true) => Opcode::MOVQ,
            (_, false) => Opcode::MOVQ_STORE,
        }
    }

    /// Where an integer of 64 bits is in memory: in its cell, or else in `room`,
    /// where it is stored first.
    fn halves(&mut self, from: Register, room: Address) -> Address {
        match Self::float(from) {
            Operand::Memory(address) => address,
            _ => {
                self.memory(Opcode::MOVQ_STORE, from, room);
                room
            }
        }
    }

    /// Brings the halves of an integer of 64 bits into registers of the processor.
    fn bring_halves(&mut self, low: Register, high: Register, from: Register) {
        match Self::float(from) {
            Operand::Memory(address) => {
                self.memory(Opcode::MOV, low, address);
                self.memory(Opcode::MOV, high, address.after(4));
            }
            _ => {
                self.two(Opcode::MOVD_TO_INTEGER, from, low);
                self.two(Opcode::PEXTRD, from, high);
                self.byte(1);
            }
        }
    }

    /// Ends the computation of the halves of an integer of 64 bits. Without a
    /// `high` one, zeros are there.
    ///
    /// They go to memory as a whole too: a load of 64 bits waits long for two
    /// stores of 32.
    fn give_halves(&mut self, to: Register, low: Register, high: Option<Register>) {
        let work = Self::work_float(to);
        self.two(Opcode::MOVD_FROM_INTEGER, work, low);
        if let Some(high) = high {
            self.two(Opcode::PINSRD, work, high);
            self.byte(1);
        }
        self.give_float(Scalar::U64, to, work);
    }

    const fn is_wide(scalar: Scalar) -> bool {
        !scalar.is_float() && scalar.bytes() == 8
    }

    const fn double(scalar: Scalar) -> u32 {
        if matches!(scalar, Scalar::F64) { Opcode::DOUBLE } else { Opcode::SINGLE }
    }

    const fn compares(scalar: Scalar) -> u32 {
        Opcode::UCOMIS | if matches!(scalar, Scalar::F64) { Opcode::SHORT } else { 0 }
    }

    /// The bits of an integer that is smaller than the registers compute with.
    const fn narrow(scalar: Scalar) -> Option<u32> {
        match scalar.bits() {
            bits @ (8 | 16) => Some(bits),
            _ => None,
        }
    }

    /// The low bits of `FIRST`, `SECOND` or `COUNT`, or 16 bits of any register of
    /// the processor, with zeros above. Of other registers the low byte has no
    /// name.
    fn cut(&mut self, bits: u32, to: Register, from: Register) {
        match bits {
            8 if from.0 < 4 => self.two(Opcode::MOVZX_BYTE, to, from),
            8 => {
                self.give(to, from);
                self.number(Opcode::AND, Operand::Register(to), 0xff);
            }
            _ => self.two(Opcode::MOVZX_SHORT, to, from),
        }
    }

    /// Cuts what a computation left above the bits of a small integer.
    fn wrap(&mut self, scalar: Scalar, register: Register) {
        if let Some(bits) = Self::narrow(scalar) {
            self.cut(bits, register, register);
        }
    }

    /// A small integer with its sign above, in a register of the processor.
    fn extend(&mut self, bits: u32, to: Register, from: Register) {
        let op = if bits == 8 { Opcode::MOVSX_BYTE } else { Opcode::MOVSX_SHORT };
        match self.operand(from) {
            Operand::Number(number) => {
                let above = u32::BITS - bits;
                self.immediate(to, ((number << above) as i32 >> above) as u32);
            }
            Operand::Register(from) if bits == 8 && from.0 >= 4 => {
                self.give(to, from);
                for shift in [Opcode::SHL, Opcode::SAR] {
                    self.with(Opcode::SHIFT_NUMBER, shift, Operand::Register(to));
                    self.byte(24);
                }
            }
            operand => self.with(op, to.0, operand),
        }
    }

    /// The value as an integer of 32 bits with its sign: in `to` for small integers
    /// with a sign, else where it is.
    fn signed(&mut self, scalar: Scalar, to: Register, a: Register) -> Operand {
        match Self::narrow(scalar) {
            Some(bits) if scalar.is_signed() => {
                self.extend(bits, to, a);
                Operand::Register(to)
            }
            _ => self.operand(a),
        }
    }

    /// As [`X86_32::signed`], in a register of the processor.
    fn hold_signed(&mut self, scalar: Scalar, to: Register, a: Register) -> Register {
        match self.signed(scalar, to, a) {
            Operand::Register(register) => register,
            _ => self.hold(to, a),
        }
    }

    /// Compares a `bool` with false.
    fn test(&mut self, condition: Register) {
        match self.operand(condition) {
            operand @ Operand::Memory(_) => self.number(Opcode::CMP, operand, 0),
            _ => {
                let condition = self.hold(Self::FIRST, condition);
                self.two(Opcode::TEST, condition, condition);
            }
        }
    }

    /// Compares two integers of a type with at most 32 bits.
    fn compare(&mut self, scalar: Scalar, a: Register, b: Register) {
        let a = self.hold_signed(scalar, Self::FIRST, a);
        let b = self.signed(scalar, Self::COUNT, b);
        self.combine(Opcode::CMP, a, b);
    }

    /// Compares two integers of 64 bits: the flags then say `less` or not, as the
    /// condition that comes out.
    fn compare_wide(&mut self, scalar: Scalar, a: Register, b: Register) -> u32 {
        let b = self.halves(b, Self::RIGHT);
        self.bring_halves(Self::FIRST, Self::SECOND, a);
        self.combine(Opcode::CMP, Self::FIRST, Operand::Memory(b));
        self.combine(Opcode::SBB, Self::SECOND, Operand::Memory(b.after(4)));
        if scalar.is_signed() { Condition::L } else { Condition::B }
    }

    /// The condition under which a comparison of the integers `a` and `b` says
    /// that `op` holds, or for `Min` and `Max` that `a` comes out.
    const fn condition(op: BinaryOp, scalar: Scalar) -> u32 {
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
        self.with(Opcode::SET + condition, 0, Operand::Register(Self::FIRST));
        let work = Self::work(to);
        self.two(Opcode::MOVZX_BYTE, work, Self::FIRST);
        self.give(to, work);
    }

    /// A move between registers of the processor under a condition.
    fn choose(&mut self, condition: u32, to: Register, from: Register) {
        self.two(Opcode::CMOV + condition, to, from);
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

    /// A jump back to an instruction that is near, under a condition.
    fn back(&mut self, condition: u32, to: usize) {
        self.byte(Opcode::SKIP_IF + condition as u8);
        let distance = to as i64 - (self.code.len() as i64 + 1);
        self.broken |= distance < i8::MIN as i64;
        self.byte(distance as u8);
    }

    /// A jump under a condition.
    fn jump_if(&mut self, condition: u32, to: Label) {
        self.byte(0x0F);
        self.byte(Opcode::JUMP_IF + condition as u8);
        self.jumps.push(Jump { at: self.code.len(), to });
        self.long(0);
    }

    /// A shift of a register of the processor by a number.
    fn shift(&mut self, way: u8, register: Register, distance: u8) {
        self.with(Opcode::SHIFT_NUMBER, way, Operand::Register(register));
        self.byte(distance);
    }

    /// Where a place is. Takes `COUNT` and `FIRST` for what is not in registers of
    /// the processor.
    fn element(&mut self, place: Place) -> Address {
        let base = self.hold(Self::COUNT, place.base);
        // (Addresses have 32 bits: sums and products wrap to the same one.)
        let offset = place.offset as i32;
        if let Operand::Number(index) = self.operand(place.index) {
            return Address { base, index: None, offset: offset.wrapping_add(index.wrapping_mul(place.stride) as i32) };
        }
        if matches!(place.stride, 1 | 2 | 4 | 8) {
            let index = self.hold(Self::FIRST, place.index);
            return Address { base, index: Some((index, place.stride.trailing_zeros())), offset };
        }
        let index = self.operand(place.index);
        self.with(Opcode::IMUL_NUMBER, Self::FIRST.0, index);
        self.long(place.stride);
        Address { base, index: Some((Self::FIRST, 0)), offset }
    }

    /// Where an element of an array is. Takes `FIRST`.
    fn array(&mut self, scalar: Scalar, array: u32, index: Register) -> Address {
        let index = self.hold(Self::FIRST, index);
        Address { base: Self::STACK, index: Some((index, scalar.bytes().trailing_zeros())), offset: self.arrays[array as usize] as i32 }
    }

    fn load_from(&mut self, scalar: Scalar, to: Register, address: Address) {
        if scalar.is_float() || Self::is_wide(scalar) {
            let work = Self::work_float(to);
            self.memory(Self::move_float(scalar, true), work, address);
            return self.give_float(scalar, to, work);
        }
        let op = match scalar.bytes() {
            1 => Opcode::MOVZX_BYTE,
            2 => Opcode::MOVZX_SHORT,
            _ => Opcode::MOV,
        };
        let work = Self::work(to);
        self.memory(op, work, address);
        self.give(to, work);
    }

    fn store_to(&mut self, scalar: Scalar, address: Address, value: Register) {
        if scalar.is_float() || Self::is_wide(scalar) {
            let value = self.hold_float(scalar, Self::FLOAT, value);
            return self.memory(Self::move_float(scalar, false), value, address);
        }
        let mut value = self.hold(Self::SECOND, value);
        if scalar.bytes() == 1 && value.0 >= 4 {
            self.bring(Self::SECOND, value);
            value = Self::SECOND;
        }
        let op = match scalar.bytes() {
            1 => Opcode::MOV_STORE_BYTE,
            2 => Opcode::MOV_STORE_SHORT,
            _ => Opcode::MOV_STORE,
        };
        self.memory(op, value, address);
    }

    /// Makes room for the frame, saves registers, and sets arrays to zero.
    fn enter(&mut self, arrays: u32, array_bytes: u32) {
        // The stack grows by pages that the system notices when they are touched
        // in order, and ends with a page that stops what goes too far.
        let (pages, rest) = (self.bytes / Self::PAGE, self.bytes % Self::PAGE);
        let stack = Operand::Register(Self::STACK);
        let top = Address { base: Self::STACK, index: None, offset: 0 };
        if pages > 0 {
            self.immediate(Self::FIRST, pages);
            let again = self.code.len();
            self.number(Opcode::SUB, stack, Self::PAGE);
            self.memory(Opcode::MOV_STORE, Self::FIRST, top);
            self.number(Opcode::SUB, Operand::Register(Self::FIRST), 1);
            self.back(Condition::NE, again);
        }
        if rest > 0 {
            self.number(Opcode::SUB, stack, rest);
        }
        for (register, offset) in self.saved.clone() {
            self.memory(Opcode::MOV_STORE, register, top.after(offset as i32));
        }
        if array_bytes > 0 {
            // Arrays start as zeros, as the interpreter has them.
            self.memory(Opcode::LEA, Self::SECOND, top.after(arrays as i32));
            self.immediate(Self::COUNT, array_bytes / 8);
            self.two(Opcode::XORPS, Self::FLOAT, Self::FLOAT);
            let again = self.code.len();
            self.memory(Opcode::MOVQ_STORE, Self::FLOAT, Address { base: Self::SECOND, index: None, offset: 0 });
            self.number(Opcode::ADD, Operand::Register(Self::SECOND), 8);
            self.number(Opcode::SUB, Operand::Register(Self::COUNT), 1);
            self.back(Condition::NE, again);
        }
    }

    /// What the function was called with: above the address to return to.
    fn called_with(&self, number: u32) -> Address {
        Address { base: Self::STACK, index: None, offset: (self.bytes + 4 + 4 * number) as i32 }
    }

    /// Calls a function with the numbers at `LEFT` and `RIGHT`, which leaves the
    /// result at `LEFT`.
    fn call(&mut self, helper: Helper) {
        for (register, offset) in self.changed.clone() {
            self.memory(Opcode::MOVQ_STORE, register, Address { base: Self::STACK, index: None, offset: offset as i32 });
        }
        self.memory(Opcode::LEA, Self::FIRST, Self::LEFT);
        self.memory(Opcode::MOV_STORE, Self::FIRST, Address { base: Self::STACK, index: None, offset: 0 });
        // (Addresses have 32 bits where this machine runs.)
        self.immediate(Self::FIRST, helper.address() as u32);
        self.with(Opcode::CALL, Opcode::CALL_NUMBER, Operand::Register(Self::FIRST));
        for (register, offset) in self.changed.clone() {
            self.memory(Opcode::MOVQ, register, Address { base: Self::STACK, index: None, offset: offset as i32 });
        }
    }

    /// Stores a float or an integer of 64 bits for a helper.
    fn pass(&mut self, scalar: Scalar, to: Address, from: Register) {
        let from = self.hold_float(scalar, Self::FLOAT, from);
        self.memory(Self::move_float(scalar, false), from, to);
    }

    /// The bits of `2^power` as a `f64`, without digits after the first.
    const fn power(power: u32) -> u64 {
        (1023 + power as u64) << 52
    }

    fn binary_float(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let op = match op {
            BinaryOp::Add => Opcode::ADDS,
            BinaryOp::Sub => Opcode::SUBS,
            BinaryOp::Mul => Opcode::MULS,
            BinaryOp::Div => Opcode::DIVS,
            BinaryOp::Min | BinaryOp::Max => {
                // `b` if it is less (or more) than `a`, else `a`: also if `b` is
                // a NaN. If `a` is one, `b` comes out.
                let (work, a) = (Self::work_float(to), self.hold_float(scalar, Self::OTHER, a));
                self.bring_float(scalar, work, b);
                self.two(if op == BinaryOp::Min { Opcode::MINS } else { Opcode::MAXS } | Self::double(scalar), work, a);
                self.two(Self::compares(scalar), a, a);
                let number = self.skip(Some(Condition::NP));
                self.bring_float(scalar, work, b);
                self.land(number);
                return self.give_float(scalar, to, work);
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                // Equal floats compare as equal and without a NaN: two flags.
                let a = self.hold_float(scalar, Self::FLOAT, a);
                self.with(Self::compares(scalar), a.0, Self::float(b));
                let (first, second, both) = match op {
                    BinaryOp::Eq => (Condition::NP, Condition::E, Opcode::AND_BYTE),
                    _ => (Condition::P, Condition::NE, Opcode::OR_BYTE),
                };
                self.with(Opcode::SET + first, 0, Operand::Register(Self::FIRST));
                self.with(Opcode::SET + second, 0, Operand::Register(Self::COUNT));
                self.two(both, Self::FIRST, Self::COUNT);
                let work = Self::work(to);
                self.two(Opcode::MOVZX_BYTE, work, Self::FIRST);
                return self.give(to, work);
            }
            _ => {
                // `a < b` is `b > a`, which a NaN does not look like.
                let b = self.hold_float(scalar, Self::FLOAT, b);
                self.with(Self::compares(scalar), b.0, Self::float(a));
                return self.set(if op == BinaryOp::Lt { Condition::A } else { Condition::AE }, to);
            }
        };
        let work = Self::work_float(to);
        self.bring_float(scalar, work, a);
        self.with(op | Self::double(scalar), work.0, Self::float(b));
        self.give_float(scalar, to, work);
    }

    fn unary_wide(&mut self, op: UnaryOp, to: Register, a: Register) {
        let (first, second, count) = (Self::FIRST, Self::SECOND, Self::COUNT);
        match op {
            UnaryOp::Neg => {
                let a = self.hold_float(Scalar::U64, Self::OTHER, a);
                let work = Self::work_float(to);
                self.two(Opcode::PXOR, work, work);
                self.two(Opcode::PSUBQ, work, a);
                self.give_float(Scalar::U64, to, work);
            }
            UnaryOp::Not => {
                let a = self.hold_float(Scalar::U64, Self::OTHER, a);
                let work = Self::work_float(to);
                self.two(Opcode::PCMPEQD, work, work);
                self.two(Opcode::PXOR, work, a);
                self.give_float(Scalar::U64, to, work);
            }
            UnaryOp::Abs => {
                // All bits are turned if the number is below zero, and one is
                // added.
                self.bring_halves(first, second, a);
                self.two(Opcode::MOV, count, second);
                self.shift(Opcode::SAR, count, 31);
                self.combine(Opcode::XOR, first, Operand::Register(count));
                self.combine(Opcode::XOR, second, Operand::Register(count));
                self.combine(Opcode::SUB, first, Operand::Register(count));
                self.combine(Opcode::SBB, second, Operand::Register(count));
                self.give_halves(to, first, Some(second));
            }
            UnaryOp::CountOnes => {
                let a = self.halves(a, Self::LEFT);
                self.memory(Opcode::POPCNT, first, a);
                self.memory(Opcode::POPCNT, second, a.after(4));
                self.combine(Opcode::ADD, first, Operand::Register(second));
                self.give_halves(to, first, None);
            }
            UnaryOp::LeadingZeros => {
                // The highest one is at `63 - zeros`. For zero, a number stands in
                // that gives 64.
                let a = self.halves(a, Self::LEFT);
                self.memory(Opcode::BSR, first, a.after(4));
                let low = self.skip(Some(Condition::E));
                self.number(Opcode::XOR, Operand::Register(first), 31);
                let done = self.skip(None);
                self.land(low);
                self.memory(Opcode::BSR, first, a);
                self.immediate(count, 127);
                self.choose(Condition::E, first, count);
                self.number(Opcode::XOR, Operand::Register(first), 63);
                self.land(done);
                self.give_halves(to, first, None);
            }
            _ => {
                let a = self.halves(a, Self::LEFT);
                self.memory(Opcode::BSF, first, a);
                let done = self.skip(Some(Condition::NE));
                self.memory(Opcode::BSF, first, a.after(4));
                self.immediate(count, 32);
                self.choose(Condition::E, first, count);
                self.number(Opcode::ADD, Operand::Register(first), 32);
                self.land(done);
                self.give_halves(to, first, None);
            }
        }
    }

    fn binary_wide(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        let (first, second, count) = (Self::FIRST, Self::SECOND, Self::COUNT);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let op = match op {
                    BinaryOp::Add => Opcode::PADDQ,
                    BinaryOp::Sub => Opcode::PSUBQ,
                    BinaryOp::And => Opcode::PAND,
                    BinaryOp::Or => Opcode::POR,
                    _ => Opcode::PXOR,
                };
                let (work, b) = (Self::work_float(to), self.hold_float(scalar, Self::OTHER, b));
                self.bring_float(scalar, work, a);
                self.two(op, work, b);
                self.give_float(scalar, to, work);
            }
            BinaryOp::Mul => {
                // The product of the low halves, and above it the products of each
                // low half with the other high one.
                let (a, b) = (self.halves(a, Self::LEFT), self.halves(b, Self::RIGHT));
                self.memory(Opcode::MOV, count, a.after(4));
                self.memory(Opcode::IMUL, count, b);
                self.memory(Opcode::MOV, first, a);
                self.memory(Opcode::MOV, second, b.after(4));
                self.two(Opcode::IMUL, second, first);
                self.combine(Opcode::ADD, count, Operand::Register(second));
                self.with(Opcode::UNARY, Opcode::MUL, Operand::Memory(b));
                self.combine(Opcode::ADD, second, Operand::Register(count));
                self.give_halves(to, first, Some(second));
            }
            BinaryOp::Div | BinaryOp::Rem => {
                self.pass(scalar, Self::LEFT, a);
                self.pass(scalar, Self::RIGHT, b);
                self.call(Helper::binary(op, scalar));
                self.load_from(scalar, to, Self::LEFT);
            }
            BinaryOp::Shr if scalar.is_signed() => {
                let b = self.halves(b, Self::RIGHT);
                self.bring_halves(first, second, a);
                self.memory(Opcode::MOV, count, b);
                // (Both count modulo 32.)
                self.two(Opcode::SHRD, second, first);
                self.with(Opcode::SHIFT, Opcode::SAR, Operand::Register(second));
                self.number(Opcode::AND, Operand::Register(count), 32);
                let near = self.skip(Some(Condition::E));
                self.two(Opcode::MOV, first, second);
                self.shift(Opcode::SAR, second, 31);
                self.land(near);
                self.give_halves(to, first, Some(second));
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                match Self::float(b) {
                    Operand::Memory(address) => self.memory(Opcode::MOV, count, address),
                    _ => self.two(Opcode::MOVD_TO_INTEGER, b, count),
                }
                self.number(Opcode::AND, Operand::Register(count), 63);
                self.two(Opcode::MOVD_FROM_INTEGER, Self::OTHER, count);
                let work = Self::work_float(to);
                self.bring_float(scalar, work, a);
                self.two(if op == BinaryOp::Shl { Opcode::PSLLQ } else { Opcode::PSRLQ }, work, Self::OTHER);
                self.give_float(scalar, to, work);
            }
            BinaryOp::Min | BinaryOp::Max => {
                // `a` stays if it is the lesser one, or if it is not.
                let less = self.compare_wide(scalar, a, b);
                let work = Self::work_float(to);
                self.bring_float(scalar, work, a);
                // (The opposite of a condition is the one beside it.)
                let stays = self.skip(Some(if op == BinaryOp::Min { less } else { less ^ 1 }));
                self.bring_float(scalar, work, b);
                self.land(stays);
                self.give_float(scalar, to, work);
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                let b = self.halves(b, Self::RIGHT);
                self.bring_halves(first, second, a);
                self.combine(Opcode::XOR, first, Operand::Memory(b));
                self.combine(Opcode::XOR, second, Operand::Memory(b.after(4)));
                self.combine(Opcode::OR, first, Operand::Register(second));
                self.set(Self::condition(op, scalar), to);
            }
            BinaryOp::Lt => {
                let less = self.compare_wide(scalar, a, b);
                self.set(less, to);
            }
            BinaryOp::Le => {
                let less = self.compare_wide(scalar, b, a);
                self.set(less ^ 1, to);
            }
        }
    }

    /// The largest (and then the least) number of a small integer if the one of 32
    /// bits in a register of the processor is outside of its range. Takes `COUNT`.
    fn clamp(&mut self, scalar: Scalar, register: Register) {
        let most = scalar.mask() as u32 >> scalar.is_signed() as u32;
        let least = if scalar.is_signed() { !most } else { 0 };
        for (limit, beyond) in [(most, Condition::G), (least, Condition::L)] {
            self.immediate(Self::COUNT, limit);
            self.combine(Opcode::CMP, register, Operand::Register(Self::COUNT));
            self.choose(beyond, register, Self::COUNT);
        }
        self.wrap(scalar, register);
    }

    /// A float as an integer of at most 32 bits with a sign, or of less without
    /// one, towards zero. Numbers that are too large give the largest integer, and
    /// a NaN gives zero.
    fn truncate(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        let (a, work) = (self.hold_float(from, Self::FLOAT, a), Self::work(to));
        let limit = if from == Scalar::F64 { Self::power(31) } else { 2f32.powi(31).to_bits() as u64 };
        self.constant(from, Self::OTHER, limit);
        // What does not fit gives the least integer, which is right for numbers
        // that are too small.
        self.two(Opcode::CVTTS2SI | Self::double(from), work, a);
        self.two(Self::compares(from), a, Self::OTHER);
        self.immediate(Self::COUNT, i32::MAX as u32);
        self.choose(Condition::AE, work, Self::COUNT);
        self.immediate(Self::COUNT, 0);
        self.two(Self::compares(from), a, a);
        self.choose(Condition::P, work, Self::COUNT);
        if Self::narrow(scalar).is_some() {
            self.clamp(scalar, work);
        }
        self.give(to, work);
    }

    /// A float as a `u32`.
    fn truncate_unsigned(&mut self, from: Scalar, to: Register, a: Register) {
        // As a `f64`, which has every `f32` and every `u32`.
        match from {
            Scalar::F32 => self.with_fresh(Opcode::CVTS2S | Opcode::SINGLE, Self::FLOAT, Self::float(a)),
            _ => self.bring_float(from, Self::FLOAT, a),
        }
        let (first, second, count) = (Self::FIRST, Self::SECOND, Self::COUNT);
        self.constant(Scalar::F64, Self::OTHER, Self::power(32));
        self.two(Self::compares(Scalar::F64), Self::FLOAT, Self::OTHER);
        let large = self.skip(Some(Condition::AE));
        self.two(Opcode::XORPS, Self::OTHER, Self::OTHER);
        self.two(Self::compares(Scalar::F64), Self::FLOAT, Self::OTHER);
        // (A NaN compares as below, in both comparisons.)
        let small = self.skip(Some(Condition::B));
        // Below 2^31 the number is converted as it is, and from there on as what
        // is above 2^31: the first gives the least integer then, which has just the
        // bit that the second lacks.
        self.two(Opcode::CVTTS2SI | Opcode::DOUBLE, first, Self::FLOAT);
        self.two(Opcode::MOV, count, first);
        self.shift(Opcode::SAR, count, 31);
        self.immediate(second, (Self::power(31) >> 32) as u32);
        self.two(Opcode::PINSRD, Self::OTHER, second);
        self.byte(1);
        self.two(Opcode::SUBS | Opcode::DOUBLE, Self::FLOAT, Self::OTHER);
        self.two(Opcode::CVTTS2SI | Opcode::DOUBLE, second, Self::FLOAT);
        self.combine(Opcode::AND, second, Operand::Register(count));
        self.combine(Opcode::OR, first, Operand::Register(second));
        let done = self.skip(None);
        self.land(small);
        self.immediate(first, 0);
        let zero = self.skip(None);
        self.land(large);
        self.immediate(first, u32::MAX);
        self.land(zero);
        self.land(done);
        self.give(to, first);
    }
}

impl Machine for X86_32 {
    // All four are saved: `esi`, `edi`, `ebp` and `ebx`.
    const INTEGERS: &'static [Register] = &[Register(6), Register(7), Register(5), Register(3)];
    const FLOATS: &'static [Register] = &[Register(2), Register(3), Register(4), Register(5), Register(6), Register(7)];
    const INTEGER_SCRATCH: [Register; 4] = [Register(8), Register(9), Register(10), Register(11)];
    const FLOAT_SCRATCH: [Register; 3] = [Register(12), Register(13), Register(14)];
    const WIDES: Wides = Wides::Floats;
    const ADDRESS: Scalar = Scalar::U32;
    const DIRECT: bool = true;

    fn direct(slot: u32) -> Option<Register> {
        u8::try_from(Self::SLOT as u32 + slot).ok().map(Register)
    }

    fn supported() -> Result<()> {
        match std::arch::is_x86_feature_detected!("sse4.1") && std::arch::is_x86_feature_detected!("popcnt") {
            true => Ok(()),
            false => Err(Error::Unavailable("machine code needs a processor with SSE4.1 and POPCNT".to_owned())),
        }
    }

    fn new(frame: &Frame, _far: bool) -> Self {
        let mut offset = Self::slot(frame.slots).offset as u32;
        let mut place = |register: &Register| {
            offset += 8;
            (*register, offset - 8)
        };
        let saved = frame.integers.iter().map(&mut place).collect();
        // A function may change every register for floats.
        let changed = frame.floats.iter().map(&mut place).collect();
        let first = offset.next_multiple_of(16);
        let arrays = frame.arrays.iter().map(|start| first + start).collect();
        // The stack pointer is 4 bytes below a multiple of 16 when a function
        // starts, and at one from here on, as functions that are called expect.
        let bytes = first + frame.array_bytes + 12;
        let (code, labels, jumps) = (Vec::new(), Vec::new(), Vec::new());
        let mut machine = Self { code, labels, jumps, broken: false, bytes, arrays, saved, changed, numbers: [None; 4] };
        machine.enter(first, frame.array_bytes);
        machine
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        for (register, offset) in self.saved.clone() {
            self.memory(Opcode::MOV, register, Address { base: Self::STACK, index: None, offset: offset as i32 });
        }
        self.number(Opcode::ADD, Operand::Register(Self::STACK), self.bytes);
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
        self.byte(Opcode::JUMP);
        self.jumps.push(Jump { at: self.code.len(), to });
        self.long(0);
    }

    fn jump_unless(&mut self, condition: Register, to: Label) {
        self.test(condition);
        self.jump_if(Condition::E, to);
    }

    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label) {
        let less = match Self::is_wide(scalar) {
            true => self.compare_wide(scalar, counter, end),
            false => {
                self.compare(scalar, counter, end);
                Self::condition(BinaryOp::Lt, scalar)
            }
        };
        self.jump_if(less, to);
    }

    fn increment(&mut self, scalar: Scalar, counter: Register) {
        if Self::is_wide(scalar) {
            // Every bit is -1, which is subtracted.
            let work = Self::work_float(counter);
            self.bring_float(scalar, work, counter);
            self.two(Opcode::PCMPEQD, Self::OTHER, Self::OTHER);
            self.two(Opcode::PSUBQ, work, Self::OTHER);
            return self.give_float(scalar, counter, work);
        }
        if Self::narrow(scalar).is_none() {
            let counter = self.operand(counter);
            return self.number(Opcode::ADD, counter, 1);
        }
        let work = Self::work(counter);
        self.bring(work, counter);
        self.number(Opcode::ADD, Operand::Register(work), 1);
        self.wrap(scalar, work);
        self.give(counter, work);
    }

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64) {
        if !scalar.is_float() && !Self::is_wide(scalar) {
            if Self::is_cell(to)
                && let Some(number) = self.numbers.get_mut((to.0 - Self::CELL) as usize)
            {
                *number = Some(bits as u32);
                return;
            }
            let work = Self::work(to);
            self.immediate(work, bits as u32);
            return self.give(to, work);
        }
        if let (Operand::Memory(address), 4) = (Self::float(to), scalar.bytes()) {
            self.with(Opcode::MOV_NUMBER_STORE, 0, Operand::Memory(address));
            return self.long(bits as u32);
        }
        // (`OTHER` and not `work_float`: steps that hold something in `FLOAT` ask
        // for constants too.)
        let work = if Self::is_cell(to) { Self::OTHER } else { to };
        let (low, high) = (bits as u32, (bits >> 32) as u32);
        match low {
            0 => self.two(Opcode::XORPS, work, work),
            _ => {
                self.immediate(Self::FIRST, low);
                self.two(Opcode::MOVD_FROM_INTEGER, work, Self::FIRST);
            }
        }
        if high != 0 {
            self.immediate(Self::FIRST, high);
            self.two(Opcode::PINSRD, work, Self::FIRST);
            self.byte(1);
        }
        self.give_float(scalar, to, work);
    }

    fn copy(&mut self, scalar: Scalar, to: Register, from: Register) {
        if scalar.is_float() || Self::is_wide(scalar) {
            let from = self.hold_float(scalar, Self::work_float(to), from);
            return self.give_float(scalar, to, from);
        }
        match self.operand(from) {
            Operand::Number(number) if Self::is_cell(to) => {
                self.with(Opcode::MOV_NUMBER_STORE, 0, Operand::Memory(Self::cell(to)));
                self.long(number);
                if let Some(number) = self.numbers.get_mut((to.0 - Self::CELL) as usize) {
                    *number = None;
                }
            }
            _ => {
                let from = self.hold(Self::work(to), from);
                self.give(to, from);
            }
        }
    }

    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register) {
        match scalar.is_float() || Self::is_wide(scalar) {
            true => {
                let from = self.hold_float(scalar, Self::FLOAT, from);
                self.memory(Self::move_float(scalar, false), from, Self::slot(slot));
            }
            false => {
                let from = self.hold(Self::FIRST, from);
                self.memory(Opcode::MOV_STORE, from, Self::slot(slot));
            }
        }
    }

    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32) {
        match scalar.is_float() || Self::is_wide(scalar) {
            true => self.load_from(scalar, to, Self::slot(slot)),
            // (Small integers have zeros above, in slots too.)
            false => self.load_from(Scalar::U32, to, Self::slot(slot)),
        }
    }

    fn argument(&mut self, scalar: Scalar, to: Register, slot: u32, shift: u32) {
        let arguments = self.called_with(0);
        self.memory(Opcode::MOV, Self::COUNT, arguments);
        let address = Address { base: Self::COUNT, index: None, offset: (8 * slot + shift / 8) as i32 };
        if Self::is_wide(scalar) {
            return self.load_from(scalar, to, address);
        }
        let work = Self::work(to);
        self.memory(Opcode::MOV, work, address);
        if scalar.bits() < u32::BITS {
            self.number(Opcode::AND, Operand::Register(work), scalar.mask() as u32);
        }
        self.give(to, work);
    }

    fn input(&mut self, to: Register, input: u32) {
        let address = self.called_with(1 + input);
        self.load_from(Scalar::U32, to, address);
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register) {
        if Self::is_wide(scalar) {
            return self.unary_wide(op, to, a);
        }
        if scalar.is_float() {
            let work = Self::work_float(to);
            match op {
                UnaryOp::Neg | UnaryOp::Abs => {
                    // The sign is the highest bit: it is turned, or all others
                    // are kept.
                    let (way, distance, combine) = match op {
                        UnaryOp::Neg => (Opcode::SHIFTS_LEFT, scalar.bits() as u8 - 1, Opcode::XORPS),
                        _ => (Opcode::SHIFTS_RIGHT, 1, Opcode::ANDPS),
                    };
                    let shift = if scalar == Scalar::F64 { Opcode::SHIFTS_QUAD } else { Opcode::SHIFTS_LONG };
                    self.two(Opcode::PCMPEQD, Self::OTHER, Self::OTHER);
                    self.with(shift, way, Operand::Register(Self::OTHER));
                    self.byte(distance);
                    self.bring_float(scalar, work, a);
                    self.two(combine, work, Self::OTHER);
                }
                UnaryOp::Sqrt => self.with_fresh(Opcode::SQRTS | Self::double(scalar), work, Self::float(a)),
                _ => {
                    let way = match op {
                        UnaryOp::Floor => 1,
                        UnaryOp::Ceil => 2,
                        UnaryOp::Trunc => 3,
                        _ => 0,
                    };
                    self.with_fresh(Opcode::ROUNDS + (scalar == Scalar::F64) as u32, work, Self::float(a));
                    // (Bit 3: the flag for results that are not exact stays.)
                    self.byte(way | 8);
                }
            }
            return self.give_float(scalar, to, work);
        }
        let work = Self::work(to);
        let bits = scalar.bits();
        match op {
            UnaryOp::Neg => {
                self.bring(work, a);
                self.with(Opcode::UNARY, Opcode::NEG, Operand::Register(work));
            }
            UnaryOp::Not if scalar == Scalar::Bool => {
                self.bring(work, a);
                self.number(Opcode::XOR, Operand::Register(work), 1);
            }
            UnaryOp::Not => {
                self.bring(work, a);
                self.with(Opcode::UNARY, Opcode::NOT, Operand::Register(work));
            }
            UnaryOp::Abs => {
                let a = self.hold_signed(scalar, work, a);
                self.bring(work, a);
                // The other sign, if that is not less than zero.
                self.two(Opcode::MOV, Self::COUNT, work);
                self.with(Opcode::UNARY, Opcode::NEG, Operand::Register(Self::COUNT));
                self.choose(Condition::NS, work, Self::COUNT);
            }
            UnaryOp::CountOnes => {
                let a = self.hold(Self::COUNT, a);
                self.two(Opcode::POPCNT, work, a);
            }
            UnaryOp::LeadingZeros => {
                // The highest one is at `width - 1 - zeros`. For zero, a number
                // stands in that gives the width.
                let a = self.hold(Self::COUNT, a);
                self.two(Opcode::BSR, work, a);
                self.immediate(Self::COUNT, 2 * bits - 1);
                self.choose(Condition::E, work, Self::COUNT);
                self.number(Opcode::XOR, Operand::Register(work), bits - 1);
            }
            _ => {
                let a = self.hold(Self::COUNT, a);
                self.two(Opcode::BSF, work, a);
                self.immediate(Self::COUNT, bits);
                self.choose(Condition::E, work, Self::COUNT);
            }
        }
        if matches!(op, UnaryOp::Neg | UnaryOp::Not | UnaryOp::Abs) {
            self.wrap(scalar, work);
        }
        self.give(to, work);
    }

    fn binary(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register) {
        if scalar.is_float() {
            return self.binary_float(op, scalar, to, a, b);
        }
        if Self::is_wide(scalar) {
            return self.binary_wide(op, scalar, to, a, b);
        }
        let work = Self::work(to);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => {
                let op = match op {
                    BinaryOp::Add => Opcode::ADD,
                    BinaryOp::Sub => Opcode::SUB,
                    BinaryOp::And => Opcode::AND,
                    BinaryOp::Or => Opcode::OR,
                    _ => Opcode::XOR,
                };
                self.bring(work, a);
                let b = self.operand(b);
                self.combine(op, work, b);
            }
            BinaryOp::Mul => match (self.operand(a), self.operand(b)) {
                (Operand::Number(number), other) | (other, Operand::Number(number)) if !matches!(other, Operand::Number(_)) => {
                    self.with(Opcode::IMUL_NUMBER, work.0, other);
                    self.long(number);
                }
                _ => {
                    self.bring(work, a);
                    let b = self.hold(Self::COUNT, b);
                    self.two(Opcode::IMUL, work, b);
                }
            },
            BinaryOp::Div | BinaryOp::Rem => {
                // The processor stops the program for a divisor of zero, and for
                // the least number divided by -1: both get their result without
                // a division. Zero is the result of the first, and the remainder
                // of the second.
                let (first, second) = (Self::FIRST, Self::SECOND);
                let b = self.hold_signed(scalar, Self::COUNT, b);
                let a = self.hold_signed(scalar, first, a);
                self.bring(first, a);
                self.two(Opcode::TEST, b, b);
                let divides = self.skip(Some(Condition::NE));
                self.immediate(first, 0);
                let zero = self.skip(None);
                self.land(divides);
                let mut least = None;
                if scalar.is_signed() {
                    self.number(Opcode::CMP, Operand::Register(b), -1i32 as u32);
                    let other = self.skip(Some(Condition::NE));
                    match op {
                        BinaryOp::Div => self.with(Opcode::UNARY, Opcode::NEG, Operand::Register(first)),
                        _ => self.immediate(first, 0),
                    }
                    least = Some(self.skip(None));
                    self.land(other);
                }
                // The dividend is `SECOND` and `FIRST` together; the quotient
                // comes to `FIRST`, the remainder to `SECOND`.
                match scalar.is_signed() {
                    true => self.byte(Opcode::CDQ),
                    false => self.immediate(second, 0),
                }
                self.with(Opcode::UNARY, if scalar.is_signed() { Opcode::IDIV } else { Opcode::DIV }, Operand::Register(b));
                if op == BinaryOp::Rem {
                    self.two(Opcode::MOV, first, second);
                }
                self.land(zero);
                least.into_iter().for_each(|least| self.land(least));
                self.two(Opcode::MOV, work, first);
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                let way = match (op, scalar.is_signed()) {
                    (BinaryOp::Shl, _) => Opcode::SHL,
                    (_, true) => Opcode::SAR,
                    (_, false) => Opcode::SHR,
                };
                let a = self.hold_signed(scalar, work, a);
                self.bring(work, a);
                match self.operand(b) {
                    Operand::Number(distance) => self.shift(way, work, (distance % scalar.bits()) as u8),
                    _ => {
                        // It counts modulo the width, which the processor does by
                        // itself for 32 bits.
                        self.bring(Self::COUNT, b);
                        if let Some(bits) = Self::narrow(scalar) {
                            self.number(Opcode::AND, Operand::Register(Self::COUNT), bits - 1);
                        }
                        self.with(Opcode::SHIFT, way, Operand::Register(work));
                    }
                }
            }
            BinaryOp::Min | BinaryOp::Max => {
                self.compare(scalar, a, b);
                // (Neither changes the flags.)
                let a = self.hold(Self::SECOND, a);
                self.bring(work, b);
                self.choose(Self::condition(op, scalar), work, a);
            }
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le => {
                self.compare(scalar, a, b);
                return self.set(Self::condition(op, scalar), to);
            }
        }
        if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem | BinaryOp::Shl | BinaryOp::Shr) {
            self.wrap(scalar, work);
        }
        self.give(to, work);
    }

    fn select(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register) {
        self.test(condition);
        if scalar.is_float() || Self::is_wide(scalar) {
            // Registers for floats have no move under a condition.
            let work = Self::work_float(to);
            self.bring_float(scalar, work, a);
            let stays = self.skip(Some(Condition::NE));
            self.bring_float(scalar, work, b);
            self.land(stays);
            return self.give_float(scalar, to, work);
        }
        // (Nothing here changes the flags.)
        let (work, a) = (Self::work(to), self.hold(Self::SECOND, a));
        self.bring(work, b);
        self.choose(Condition::NE, work, a);
        self.give(to, work);
    }

    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float()) {
            (true, true) if from != scalar => {
                let work = Self::work_float(to);
                self.with_fresh(Opcode::CVTS2S | Self::double(from), work, Self::float(a));
                self.give_float(scalar, to, work);
            }
            (true, true) => self.copy(scalar, to, a),
            (false, true) | (true, false) if Self::is_wide(from) || Self::is_wide(scalar) => {
                self.pass(from, Self::LEFT, a);
                if from == Scalar::F32 {
                    // (A number has zeros above.)
                    self.with(Opcode::MOV_NUMBER_STORE, 0, Operand::Memory(Self::LEFT.after(4)));
                    self.long(0);
                }
                self.call(Helper::cast(from, scalar));
                self.load_from(scalar, to, Self::LEFT);
            }
            (false, true) if from == Scalar::U32 => {
                // As the last digits of a `f64` of 2^52, which is then subtracted:
                // so far nothing is rounded.
                self.bring(Self::COUNT, a);
                self.two(Opcode::MOVD_FROM_INTEGER, Self::FLOAT, Self::COUNT);
                self.two(Opcode::XORPS, Self::OTHER, Self::OTHER);
                self.immediate(Self::FIRST, (Self::power(52) >> 32) as u32);
                for register in [Self::FLOAT, Self::OTHER] {
                    self.two(Opcode::PINSRD, register, Self::FIRST);
                    self.byte(1);
                }
                self.two(Opcode::SUBS | Opcode::DOUBLE, Self::FLOAT, Self::OTHER);
                if scalar == Scalar::F32 {
                    self.two(Opcode::CVTS2S | Opcode::DOUBLE, Self::FLOAT, Self::FLOAT);
                }
                self.give_float(scalar, to, Self::FLOAT);
            }
            (false, true) => {
                // Every other integer is one of 32 bits with a sign.
                let (a, work) = (self.hold_signed(from, Self::FIRST, a), Self::work_float(to));
                self.with_fresh(Opcode::CVTSI2S | Self::double(scalar), work, Operand::Register(a));
                self.give_float(scalar, to, work);
            }
            (true, false) if scalar == Scalar::U32 => self.truncate_unsigned(from, to, a),
            (true, false) => self.truncate(from, scalar, to, a),
            (false, false) if Self::is_wide(from) && Self::is_wide(scalar) => self.copy(scalar, to, a),
            (false, false) if Self::is_wide(from) => {
                match Self::float(a) {
                    Operand::Memory(address) => self.memory(Opcode::MOV, Self::FIRST, address),
                    _ => self.two(Opcode::MOVD_TO_INTEGER, a, Self::FIRST),
                }
                self.wrap(scalar, Self::FIRST);
                self.give(to, Self::FIRST);
            }
            (false, false) if Self::is_wide(scalar) => {
                let a = self.hold_signed(from, Self::FIRST, a);
                match from.is_signed() {
                    true => {
                        self.bring(Self::FIRST, a);
                        self.byte(Opcode::CDQ);
                        self.give_halves(to, Self::FIRST, Some(Self::SECOND));
                    }
                    false => self.give_halves(to, a, None),
                }
            }
            (false, false) => {
                let work = Self::work(to);
                match from.is_signed() && scalar.bits() > from.bits() {
                    true => {
                        let a = self.hold_signed(from, work, a);
                        self.bring(work, a);
                    }
                    false => self.bring(work, a),
                }
                self.wrap(scalar, work);
                self.give(to, work);
            }
        }
    }

    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register) {
        match (from.is_float(), scalar.is_float(), scalar.bytes()) {
            // (This instruction names the register for floats first.)
            (true, false, 4) => match Self::float(a) {
                Operand::Memory(address) => self.load_from(scalar, to, address),
                _ => {
                    let work = Self::work(to);
                    self.two(Opcode::MOVD_TO_INTEGER, a, work);
                    self.give(to, work);
                }
            },
            (false, true, 4) => {
                let (a, work) = (self.hold(Self::FIRST, a), Self::work_float(to));
                self.two(Opcode::MOVD_FROM_INTEGER, work, a);
                self.give_float(scalar, to, work);
            }
            // Both are in registers of one kind.
            _ => self.copy(scalar, to, a),
        }
    }

    fn load(&mut self, scalar: Scalar, to: Register, place: Place) {
        let address = self.element(place);
        self.load_from(scalar, to, address);
    }

    fn store(&mut self, scalar: Scalar, place: Place, value: Register) {
        let address = self.element(place);
        self.store_to(scalar, address, value);
    }

    fn address(&mut self, to: Register, place: Place) {
        let (address, work) = (self.element(place), Self::work(to));
        self.memory(Opcode::LEA, work, address);
        self.give(to, work);
    }

    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register) {
        let address = self.array(scalar, array, index);
        self.load_from(scalar, to, address);
    }

    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register) {
        let address = self.array(scalar, array, index);
        self.store_to(scalar, address, value);
    }

    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register) {
        let (first, second, count) = (Self::FIRST, Self::SECOND, Self::COUNT);
        let kept = if op == AtomicOp::Max { BinaryOp::Max } else { BinaryOp::Min };
        if Self::is_wide(scalar) {
            // The new value is stored if no other thread came between; else
            // `SECOND` and `FIRST` have what that one left, and everything is done
            // again. (`ebx` and `esi` may hold values: they are kept in `LEFT`.)
            let (low, place) = (Register(3), Register(6));
            let value = self.halves(value, Self::RIGHT);
            self.memory(Opcode::MOV_STORE, low, Self::LEFT);
            self.memory(Opcode::MOV_STORE, place, Self::LEFT.after(4));
            self.bring(place, address);
            let target = Address { base: place, index: None, offset: 0 };
            self.memory(Opcode::MOV, first, target);
            self.memory(Opcode::MOV, second, target.after(4));
            let again = self.code.len();
            self.two(Opcode::MOV, low, first);
            self.two(Opcode::MOV, count, second);
            let halves = match op {
                AtomicOp::Add => Some((Opcode::ADD, Opcode::ADC)),
                AtomicOp::And => Some((Opcode::AND, Opcode::AND)),
                AtomicOp::Or => Some((Opcode::OR, Opcode::OR)),
                AtomicOp::Xor => Some((Opcode::XOR, Opcode::XOR)),
                AtomicOp::Min | AtomicOp::Max | AtomicOp::Exchange => None,
            };
            let (low_value, high_value) = (Operand::Memory(value), Operand::Memory(value.after(4)));
            match halves {
                Some((below, above)) => {
                    self.combine(below, low, low_value);
                    self.combine(above, count, high_value);
                }
                None => {
                    let mut stays = None;
                    if op != AtomicOp::Exchange {
                        self.combine(Opcode::CMP, low, low_value);
                        self.combine(Opcode::SBB, count, high_value);
                        self.two(Opcode::MOV, count, second);
                        let condition = match (op, scalar.is_signed()) {
                            (AtomicOp::Min, true) => Condition::L,
                            (AtomicOp::Min, false) => Condition::B,
                            (_, true) => Condition::GE,
                            (_, false) => Condition::AE,
                        };
                        stays = Some(self.skip(Some(condition)));
                    }
                    self.with(Opcode::MOV, low.0, low_value);
                    self.with(Opcode::MOV, count.0, high_value);
                    stays.into_iter().for_each(|stays| self.land(stays));
                }
            }
            self.byte(Opcode::LOCK);
            self.with(Opcode::CMPXCHG8B, Opcode::CMPXCHG8B_NUMBER, Operand::Memory(target));
            self.back(Condition::NE, again);
            self.memory(Opcode::MOV, low, Self::LEFT);
            self.memory(Opcode::MOV, place, Self::LEFT.after(4));
            return self.give_halves(to, first, Some(second));
        }
        let place = Address { base: self.hold(count, address), index: None, offset: 0 };
        if matches!(op, AtomicOp::Add | AtomicOp::Exchange) {
            // One instruction leaves the old value in the register.
            self.bring(first, value);
            if op == AtomicOp::Add {
                self.byte(Opcode::LOCK);
            }
            self.memory(if op == AtomicOp::Add { Opcode::XADD } else { Opcode::XCHG }, first, place);
            return self.give(to, first);
        }
        // As above, with `FIRST` alone.
        self.memory(Opcode::MOV, first, place);
        let again = self.code.len();
        match op {
            AtomicOp::Min | AtomicOp::Max => {
                self.bring(second, value);
                self.two(Opcode::OPERATION | (Opcode::CMP as u32) << 3, first, second);
                self.choose(Self::condition(kept, scalar), second, first);
            }
            _ => {
                let op = match op {
                    AtomicOp::And => Opcode::AND,
                    AtomicOp::Or => Opcode::OR,
                    _ => Opcode::XOR,
                };
                self.two(Opcode::MOV, second, first);
                let value = self.operand(value);
                self.combine(op, second, value);
            }
        }
        self.byte(Opcode::LOCK);
        self.memory(Opcode::CMPXCHG, second, place);
        self.back(Condition::NE, again);
        self.give(to, first);
    }

    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register) {
        let (first, second, count) = (Self::FIRST, Self::SECOND, Self::COUNT);
        if Self::is_wide(scalar) {
            // (As in `atomic`.)
            let (low, place) = (Register(3), Register(6));
            let new = self.halves(new, Self::RIGHT);
            self.bring_halves(first, second, expected);
            self.memory(Opcode::MOV_STORE, low, Self::LEFT);
            self.memory(Opcode::MOV_STORE, place, Self::LEFT.after(4));
            self.bring(place, address);
            self.memory(Opcode::MOV, low, new);
            self.memory(Opcode::MOV, count, new.after(4));
            self.byte(Opcode::LOCK);
            self.with(Opcode::CMPXCHG8B, Opcode::CMPXCHG8B_NUMBER, Operand::Memory(Address { base: place, index: None, offset: 0 }));
            self.memory(Opcode::MOV, low, Self::LEFT);
            self.memory(Opcode::MOV, place, Self::LEFT.after(4));
            return self.give_halves(to, first, Some(second));
        }
        // `FIRST` holds what is expected, and then what was there.
        let place = Address { base: self.hold(count, address), index: None, offset: 0 };
        self.bring(first, expected);
        let new = self.hold(second, new);
        self.byte(Opcode::LOCK);
        self.memory(Opcode::CMPXCHG, new, place);
        self.give(to, first);
    }
}
