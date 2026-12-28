//! Random loops inside of each other, whose indices leave their buffers now and then.
//!
//! The interpreter is the measure: it asks for each index, and no loop is rearranged for it. (What
//! the operations themselves give is the subject of `tests/random`.)

mod common;

use common::Devices;
use mibri::ir::*;
use mibri::kernel::Global;
use mibri::{BackendKind, Device, DeviceOptions, Engine, Engines, Invocation};

/// Elements around each buffer that show who reads or writes outside.
const WALL: usize = 1024;

#[derive(Clone)]
struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) % end as u64) as usize
    }

    fn pick<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.below(list.len())]
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// A buffer of the kernel: where it starts, and how many elements it has.
#[derive(Clone, Copy)]
struct Memory {
    root: Root,
    length: ValueID,
}

/// Makes the body of a kernel.
struct Maker {
    random: Random,
    /// Numbers of the loops around, and others that are known here.
    known: Vec<ValueID>,
    /// Arguments: small numbers, some below zero, and any.
    small: Vec<ValueID>,
    signed: Vec<ValueID>,
    wild: Vec<ValueID>,
    position: ValueID,
    from: Memory,
    bytes: Memory,
    marks: Memory,
    counts: Memory,
    /// Several invocations may write there, so all write the same.
    sums: Vec<LocalID>,
    left: u32,
}

impl Maker {
    fn with<R>(f: impl FnOnce(&mut Builder) -> R) -> R {
        // SAFETY: every address has the length of its buffer as its bound.
        unsafe { Builder::access(f) }
    }

    fn emit(scalar: Scalar, op: Op) -> ValueID {
        Self::with(|b| b.emit(scalar, op))
    }

    fn number(scalar: Scalar, value: i64) -> ValueID {
        Self::with(|b| b.constant(Constant::integer(scalar, value as i128)))
    }

    fn binary(op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        Self::emit(Self::with(|b| b.scalar(a)), Op::Binary(op, a, b))
    }

    fn cast(to: Scalar, a: ValueID) -> ValueID {
        if Self::with(|b| b.scalar(a)) == to { a } else { Self::emit(to, Op::Cast(a)) }
    }

    fn leaf(&mut self, scalar: Scalar) -> ValueID {
        const EDGES: [i64; 12] = [0, 1, 2, 7, 8, 63, 64, -1, -9, 1 << 20, 1 << 30, 1 << 31];
        let value = match self.random.below(12) {
            0..=5 if !self.known.is_empty() => self.random.pick(&self.known),
            0..=7 => self.position,
            8 => self.random.pick(&self.small),
            9 => self.random.pick(&self.signed),
            10 if self.random.one_in(3) => self.random.pick(&self.wild),
            _ if self.random.one_in(4) => return Self::number(scalar, self.random.pick(&EDGES)),
            _ => return Self::number(scalar, self.random.below(70) as i64),
        };
        Self::cast(scalar, value)
    }

    /// A number that is mostly a sum of others, as indices are.
    fn expression(&mut self, scalar: Scalar, depth: u32) -> ValueID {
        if depth == 0 {
            return self.leaf(scalar);
        }
        let a = self.expression(scalar, depth - 1);
        match self.random.below(12) {
            0..=3 => Self::binary(BinaryOp::Add, a, self.leaf(scalar)),
            4 => Self::binary(BinaryOp::Sub, a, self.leaf(scalar)),
            5 => Self::binary(BinaryOp::Sub, self.leaf(scalar), a),
            6 => {
                let by = self.random.pick(&[2, 3, 4, 8, -1, -2, 1 << 16, 1 << 31]);
                Self::binary(BinaryOp::Mul, a, Self::number(scalar, by))
            }
            7 => {
                let by = Self::cast(scalar, self.random.pick(&self.small));
                Self::binary(BinaryOp::Mul, a, by)
            }
            8 => {
                use BinaryOp::{And, Div, Rem, Shl, Shr};
                let ways = [
                    (Div, 2),
                    (Div, 3),
                    (Div, 4),
                    (Shr, 1),
                    (Shr, 31),
                    (Rem, 2),
                    (Rem, 16),
                    (And, 3),
                    (And, -4),
                    (Shl, 3),
                ];
                let (op, by) = self.random.pick(&ways);
                Self::binary(op, a, Self::number(scalar, by))
            }
            9 => Self::binary(self.random.pick(&[BinaryOp::Min, BinaryOp::Max]), a, self.leaf(scalar)),
            10 => {
                let (condition, b) = (self.condition(1), self.leaf(scalar));
                Self::emit(scalar, Op::Select(condition, a, b))
            }
            _ => Self::cast(scalar, Self::cast(if scalar == Scalar::U32 { Scalar::I32 } else { Scalar::U32 }, a)),
        }
    }

    fn condition(&mut self, depth: u32) -> ValueID {
        if depth > 0 && self.random.one_in(3) {
            let (a, b) = (self.condition(depth - 1), self.condition(depth - 1));
            return Self::binary(self.random.pick(&[BinaryOp::And, BinaryOp::Or]), a, b);
        }
        let scalar = self.random.pick(&[Scalar::U32, Scalar::I32]);
        let (a, b) = (self.expression(scalar, depth), self.leaf(scalar));
        let (a, b) = if self.random.one_in(2) { (a, b) } else { (b, a) };
        use CompareOp::{Eq, Ge, Gt, Le, Lt, Ne};
        Self::emit(Scalar::Bool, Op::Compare(self.random.pick(&[Lt, Le, Gt, Ge, Eq, Ne]), a, b))
    }

    fn address(&mut self, memory: Memory, stride: u32) -> Address {
        let depth = self.random.below(4) as u32;
        let index = self.expression(Scalar::U32, depth);
        Address { root: memory.root, base: None, index, stride, offset: 0, bound: Some(memory.length) }
    }

    fn load(&mut self) -> ValueID {
        if self.random.one_in(4) {
            let address = self.address(self.bytes, 1);
            return Self::cast(Scalar::U32, Self::emit(Scalar::U8, Op::Load(address)));
        }
        let address = self.address(self.from, 4);
        Self::emit(Scalar::U32, Op::Load(address))
    }

    fn block(&mut self, depth: u32, in_loop: bool) -> Block {
        Self::with(Builder::open);
        let known = self.known.len();
        for _ in 0..1 + self.random.below(4) {
            self.statement(depth, in_loop);
        }
        self.known.truncate(known);
        Self::with(Builder::close)
    }

    /// Where a loop starts or ends.
    fn end(&mut self, scalar: Scalar, is_start: bool) -> ValueID {
        let is_signed = scalar == Scalar::I32;
        match self.random.below(6) {
            0 if is_start => Self::number(scalar, 0),
            0 | 1 => Self::cast(scalar, self.random.pick(if is_signed { &self.signed } else { &self.small })),
            2 => Self::number(scalar, self.random.below(40) as i64 - if is_signed { 12 } else { 0 }),
            3 if !self.known.is_empty() => {
                // (Few rounds, whatever the number is.)
                let number = Self::cast(scalar, self.random.pick(&self.known));
                let number = Self::binary(BinaryOp::Min, number, Self::number(scalar, 40));
                Self::binary(BinaryOp::Max, number, Self::number(scalar, if is_signed { -9 } else { 0 }))
            }
            _ => Self::cast(scalar, self.random.pick(&self.small)),
        }
    }

    fn statement(&mut self, depth: u32, in_loop: bool) {
        if self.left == 0 {
            return;
        }
        self.left -= 1;
        let push = |statement: Statement| Self::with(|b| b.push(statement));
        match self.random.below(13) {
            0..=3 if depth > 0 => {
                let scalar = self.random.pick(&[Scalar::U32, Scalar::I32]);
                let (start, end) = (self.end(scalar, true), self.end(scalar, false));
                let index = Self::with(|b| b.new_value(scalar));
                self.known.push(index);
                let body = self.block(depth - 1, true);
                self.known.pop();
                push(Statement::For { index, start, end, body });
            }
            4 | 5 if depth > 0 => {
                let condition = self.condition(2);
                let then = self.block(depth - 1, in_loop);
                let otherwise = if self.random.one_in(2) { self.block(depth - 1, in_loop) } else { Block::new() };
                push(Statement::If { condition, then, otherwise });
            }
            6 => {
                let (address, value) = (self.address(self.marks, 4), Self::number(Scalar::U32, 5));
                push(Statement::Store { address, value });
            }
            7 => {
                let (address, value) = (self.address(self.counts, 4), Self::number(Scalar::U32, 3));
                Self::emit(Scalar::U32, Op::Atomic { op: AtomicOp::Add, place: MemoryPlace::Buffer(address), value });
            }
            // What memory says is the same for the loops that follow.
            8 => {
                let value = self.load();
                self.known.push(Self::binary(BinaryOp::Rem, value, Self::number(Scalar::U32, 90)));
            }
            9 if in_loop && self.random.one_in(3) => {
                let condition = self.condition(1);
                let exit = if self.random.one_in(4) { Statement::Break } else { Statement::Continue };
                push(Statement::If { condition, then: vec![exit], otherwise: Block::new() });
            }
            _ => {
                let (part, id) = (self.load(), self.random.pick(&self.sums));
                let old = Self::emit(Scalar::U32, Op::LoadLocal { id, index: None });
                use BinaryOp::{Add, And, Max, Min, Mul, Or, Xor};
                let value = if self.random.one_in(3) {
                    // The order of these matters.
                    Self::binary(Add, Self::binary(Mul, old, Self::number(Scalar::U32, 31)), part)
                } else {
                    Self::binary(self.random.pick(&[Add, Add, Add, Min, Max, Xor, Or, And]), old, part)
                };
                push(Statement::StoreLocal { id, index: None, value });
            }
        }
    }
}

struct Trial;

impl Trial {
    const SUMS: usize = 3;
    const ROW: u32 = 200;

    fn wall(length: usize, value: impl Fn(usize) -> u32) -> Vec<u32> {
        let outside = |i: usize| 0x5a5a_5a5a ^ (i as u32) << 8;
        let all = 0..length + 2 * WALL;
        all.map(|i| if (WALL..WALL + length).contains(&i) { value(i - WALL) } else { outside(i) }).collect()
    }

    /// Runs the kernel of a seed, and gives all that it could have written.
    fn run(device: &Device, seed: u64) -> Vec<Vec<u32>> {
        let mut random = Random((seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let workgroup = [random.pick(&[64, 64, 1, 13, 8, 4, 16]), random.pick(&[1, 1, 1, 2]), 1];
        let size = [1 + random.below(150) as u32, workgroup[1], 1];
        let [from, bytes, marks] = [(); 3].map(|()| random.pick(&[1, 7, 16, 33, 64, 100, 129, 300]));
        let results = Self::SUMS * Self::ROW as usize * 2;

        let inside = |length: usize| WALL..WALL + length;
        let numbers = Self::wall(from, |i| (i as u32 + 1).wrapping_mul(2654435761) | 1);
        let small: Vec<u8> = (0..bytes + 2 * WALL).map(|i| (i * 37 + 11) as u8 | 1).collect();
        let (numbers, small) = (device.buffer_from(&numbers).unwrap(), device.buffer_from(&small).unwrap());
        let written = [results, marks, marks].map(|length| device.buffer_from(&Self::wall(length, |_| 1)).unwrap());

        let mut invocation = Invocation::new(Stage::Compute, "nest", "tests/nests.rs");
        invocation.workgroup(workgroup);
        invocation.constant(&seed);
        invocation.buffer(&numbers.slice(inside(from)), Access::Read);
        invocation.buffer(&small.slice(inside(bytes)), Access::Read);
        for (buffer, length) in written.iter().zip([results, marks, marks]) {
            invocation.buffer(&buffer.slice(inside(length)), Access::ReadWrite);
        }
        for list in [
            [0, 1, 5, 8, 16, 31, 33, 40],
            [-20, -3, -1, 0, 1, 9, 30, 37].map(|n: i32| n as u32),
            [0, 2, 60, u32::MAX, u32::MAX - 9, 1 << 31, i32::MAX as u32, 1 << 30],
        ] {
            (0..3).for_each(|_| invocation.data(&random.pick(&list)));
        }
        invocation.body(move || Self::describe(random.clone()));
        device.run(invocation, size).unwrap();
        written.iter().map(|buffer| buffer.read().unwrap()).collect()
    }

    fn describe(random: Random) {
        let memory = |size: u32, access: Access| {
            Maker::with(|b| {
                let (root, offset) = b.buffer_parameter(size, size, access);
                Memory { root, length: b.argument(Scalar::U32, offset + 8) }
            })
        };
        let [from, bytes] = [4, 1].map(|size| memory(size, Access::Read));
        let [out, marks, counts] = [(); 3].map(|()| memory(4, Access::ReadWrite));
        let numbers = |scalar: Scalar| -> Vec<ValueID> {
            let one = || {
                Maker::with(|b| {
                    let offset = b.data_parameter(4, 4);
                    b.argument(scalar, offset)
                })
            };
            (0..3).map(|_| one()).collect()
        };
        let [small, signed, wild] = [Scalar::U32, Scalar::I32, Scalar::U32].map(numbers);
        let id = Global::id();
        let (x, y) = (id.x().id(), id.y().id());
        let sums: Vec<_> = (0..Self::SUMS).map(|_| Maker::with(|b| b.local(Scalar::U32, None))).collect();
        let (known, results) = (Vec::new(), sums.clone());
        let mut maker =
            Maker { random, known, small, signed, wild, position: x, from, bytes, marks, counts, sums, left: 24 };
        (0..4).for_each(|_| maker.statement(3, false));
        // Each invocation has a place of its own for its results.
        let number = |n: u32| Maker::number(Scalar::U32, n as i64);
        let place = Maker::binary(BinaryOp::Add, Maker::binary(BinaryOp::Mul, y, number(Self::ROW)), x);
        let place = Maker::binary(BinaryOp::Mul, place, number(Self::SUMS as u32));
        for (i, id) in (0..).zip(results) {
            let value = Maker::emit(Scalar::U32, Op::LoadLocal { id, index: None });
            let index = Maker::binary(BinaryOp::Add, place, number(i));
            let address = Address { root: out.root, base: None, index, stride: 4, offset: 0, bound: Some(out.length) };
            Maker::with(|b| b.push(Statement::Store { address, value }));
        }
    }
}

/// `MIBRI_TEST_SEEDS=<first>,<count>` tries other kernels.
#[test]
fn loops_give_the_same_with_and_without_questions() {
    let info = Device::list().into_iter().find(|info| info.backend == BackendKind::CPU).unwrap();
    let options = DeviceOptions { engines: Engines::only(Engine::Interpreter), ..DeviceOptions::default() };
    let measure = Device::open(&info, options).unwrap();
    let asked = std::env::var("MIBRI_TEST_SEEDS").ok().map(|text| {
        let (first, count) = text.split_once(',').expect("two numbers");
        (first.parse::<u64>().unwrap(), count.parse::<u64>().unwrap())
    });
    // Kernels that become a part of the tests take much longer to compile.
    let is_ahead = cfg!(mibri_precompiled) || std::env::var_os("MIBRI_TEST_RECORD").is_some();
    Devices::each(|device| {
        let is_fast = device.info().backend == BackendKind::CPU && !is_ahead;
        let (first, count) = asked.unwrap_or((0, if is_fast { 600 } else { 60 }));
        for seed in first..first + count {
            let found = Trial::run(device, seed);
            if std::env::var_os("MIBRI_TEST_RECORD").is_some() {
                continue;
            }
            for (what, (found, expected)) in found.iter().zip(Trial::run(&measure, seed)).enumerate() {
                let wrong = found.iter().zip(&expected).position(|(a, b)| a != b);
                assert_eq!(wrong.map(|i| i as i64 - WALL as i64), None, "seed {seed}, buffer {what}");
            }
        }
    });
}
