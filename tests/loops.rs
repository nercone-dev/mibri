//! The division of loops (`ir::Loops`), looked at from outside: random kernels are
//! run before and after it, on memory that does not exist, so that buffers can have
//! any length up to 2^32 - 1. Every access that is not checked has to be inside, and
//! both have to do the same.

use mibri::ir::*;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn edge(&mut self) -> u32 {
        let base = [0u32, 1 << 31, u32::MAX, 1 << 30, 1 << 16, 100, 0, 0][self.below(8) as usize];
        match self.below(6) {
            0 => self.next() as u32,
            _ => base.wrapping_add(self.below(9) as u32).wrapping_sub(4),
        }
    }
    fn small(&mut self) -> u32 {
        [0, 1, 2, 3, 4, 5, 7, 8, 16, u32::MAX, u32::MAX - 1, (1 << 31) - 1, 1 << 31, (1 << 31) + 1, 1 << 30, 3 << 29]
            [self.below(16) as usize]
    }
}

#[derive(Clone, PartialEq, Debug)]
enum Event {
    Load(u32, i64),
    Store(u32, i64, u64),
    Atomic(u32, i64, u64),
    Element(u32, i64),
}
enum Flow {
    Next,
    Break,
    Continue,
    Return,
    Fuel,
}
struct Machine<'a> {
    kernel: &'a Kernel,
    values: Vec<u64>,
    locals: Vec<u64>,
    params: Vec<u64>,
    memory: HashMap<(u32, i64), u64>,
    arrays: HashMap<(u32, i64), u64>,
    events: Vec<Event>,
    row: [u64; 2],
    fuel: u32,
    unchecked: u32,
    depth: u32,
    strict: bool,
}
impl Machine<'_> {
    fn place(&mut self, a: &Access) -> Option<i64> {
        let index = self.values[a.index.index()] as i64 + a.displacement as i64;
        let length = self.params[a.buffer as usize] as i64;
        let inside = (0..length).contains(&index);
        if !a.checked {
            self.unchecked += 1;
            assert!(inside || (!self.strict && index == 0), "unchecked access at {index} of {length}");
        }
        inside.then_some(index)
    }
    fn element(&mut self, array: Array, index: Value, checked: bool) -> Option<i64> {
        let index = self.values[index.index()] as i64;
        let length = self.kernel.arrays[array.0 as usize].1 as i64;
        let inside = index < length;
        if !checked {
            self.unchecked += 1;
            assert!(inside, "unchecked element at {index} of {length}");
        }
        inside.then_some(index)
    }
    fn fresh(buffer: u32, index: i64) -> u64 {
        ((index as u64 ^ (buffer as u64) << 40).wrapping_mul(0x9e3779b97f4a7c15) >> 60) & 7
    }
    fn operation(&mut self, op: &Operation, scalar: Scalar) -> u64 {
        let v = |m: &Self, x: Value| m.values[x.index()];
        let of = |m: &Self, x: Value| m.kernel.scalar(x);
        let _ = scalar;
        match *op {
            Operation::Constant(_, b) => b,
            Operation::Parameter(p) => self.params[p as usize],
            Operation::Length(b) => self.params[b as usize],
            Operation::Id(_) => 1,
            Operation::Size(_) => 3,
            Operation::Bound(Bound::Start) => self.row[0],
            Operation::Bound(Bound::End) => self.row[1],
            Operation::Unary(o, a) => Arithmetic::unary(o, of(self, a), v(self, a)).unwrap(),
            Operation::Binary(o, a, b) => Arithmetic::binary(o, of(self, a), v(self, a), v(self, b)).unwrap(),
            Operation::Select(c, a, b) => {
                if v(self, c) != 0 {
                    v(self, a)
                } else {
                    v(self, b)
                }
            }
            Operation::Cast(a, to) => Arithmetic::cast(of(self, a), to, v(self, a)).unwrap(),
            Operation::Bitcast(a, _) => v(self, a),
            Operation::Load { access, .. } => match self.place(&access) {
                None => 0,
                Some(i) => {
                    let x = *self.memory.get(&(access.buffer, i)).unwrap_or(&Self::fresh(access.buffer, i));
                    self.events.push(Event::Load(access.buffer, i));
                    x
                }
            },
            Operation::LoadLocal(l) => self.locals[l.0 as usize],
            Operation::LoadElement { array, index, checked } => match self.element(array, index, checked) {
                None => 0,
                Some(i) => {
                    self.events.push(Event::Element(array.0, i));
                    *self.arrays.get(&(array.0, i)).unwrap_or(&0)
                }
            },
            Operation::Atomic { access, value, .. } => match self.place(&access) {
                None => 0,
                Some(i) => {
                    let old = *self.memory.get(&(access.buffer, i)).unwrap_or(&Self::fresh(access.buffer, i));
                    let new = (old + v(self, value)) & 0xffff_ffff;
                    self.memory.insert((access.buffer, i), new);
                    self.events.push(Event::Atomic(access.buffer, i, new));
                    old
                }
            },
            Operation::CompareExchange { .. } => unreachable!(),
        }
    }
    fn block(&mut self, block: &Block) -> Flow {
        for s in block {
            if self.fuel == 0 {
                return Flow::Fuel;
            }
            self.fuel -= 1;
            match s {
                Statement::Compute(x, op) => {
                    let r = self.operation(op, self.kernel.scalar(*x));
                    self.values[x.index()] = r;
                }
                Statement::StoreLocal(l, x) => self.locals[l.0 as usize] = self.values[x.index()],
                Statement::StoreElement { array, index, value, checked } => {
                    if let Some(i) = self.element(*array, *index, *checked) {
                        let x = self.values[value.index()];
                        self.arrays.insert((array.0, i), x);
                        self.events.push(Event::Element(array.0, i));
                    }
                }
                Statement::Store { access, value } => {
                    if let Some(i) = self.place(access) {
                        let x = self.values[value.index()];
                        self.memory.insert((access.buffer, i), x);
                        self.events.push(Event::Store(access.buffer, i, x));
                    }
                }
                Statement::If(c, a, b) => {
                    let f = if self.values[c.index()] != 0 { self.block(a) } else { self.block(b) };
                    if !matches!(f, Flow::Next) {
                        return f;
                    }
                }
                Statement::Loop(b) => loop {
                    match self.block(b) {
                        Flow::Next | Flow::Continue => {}
                        Flow::Break => break,
                        f => return f,
                    }
                    if self.fuel == 0 {
                        return Flow::Fuel;
                    }
                },
                Statement::For { counter, start, end, body } => {
                    let top = self.depth == 0;
                    self.depth += 1;
                    let scalar = self.kernel.scalar(*counter);
                    let (mut i, end) = (self.values[start.index()], self.values[end.index()]);
                    let mut out = Flow::Next;
                    while Arithmetic::binary(BinaryOp::Lt, scalar, i, end) == Some(1) {
                        if self.fuel == 0 {
                            return Flow::Fuel;
                        }
                        self.fuel -= 1;
                        self.values[counter.index()] = i;
                        match self.block(body) {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            Flow::Return if top => {}
                            f => {
                                out = f;
                                break;
                            }
                        }
                        i = i.wrapping_add(1) & scalar.mask();
                    }
                    self.depth -= 1;
                    if !matches!(out, Flow::Next) {
                        return out;
                    }
                }
                Statement::Break => return Flow::Break,
                Statement::Continue => return Flow::Continue,
                Statement::Return => return Flow::Return,
            }
        }
        Flow::Next
    }
}

struct Gen {
    rng: Rng,
    pool: Vec<Vec<Value>>,
    buffers: u32,
    values: u32,
    arrays: Vec<Array>,
    locals: Vec<Local>,
    statements: u32,
}
impl Gen {
    fn b<R>(f: impl FnOnce(&mut Builder) -> R) -> R {
        Builder::with(f)
    }
    fn pick(&mut self) -> Value {
        let n: usize = self.pool.iter().map(Vec::len).sum();
        let recent = self.rng.below(2) == 0;
        let k =
            if recent { n - 1 - self.rng.below(n.min(6) as u64) as usize } else { self.rng.below(n as u64) as usize };
        *self.pool.iter().flatten().nth(k).unwrap()
    }
    fn push(&mut self, v: Value) {
        self.pool.last_mut().unwrap().push(v);
    }
    fn constant(&mut self) -> Value {
        let c = if self.rng.below(3) == 0 { self.rng.edge() } else { self.rng.small() };
        Self::b(|b| b.constant(Scalar::U32, c as u64))
    }
    fn expression(&mut self) {
        let a = self.pick();
        let c = if self.rng.below(2) == 0 { self.constant() } else { self.pick() };
        let v = match self.rng.below(14) {
            0..=4 => Self::b(|b| b.binary(BinaryOp::Add, a, c)),
            5 | 6 => Self::b(|b| b.binary(BinaryOp::Sub, a, c)),
            7 | 8 => {
                let c = self.constant();
                Self::b(|b| b.binary(BinaryOp::Mul, a, c))
            }
            9 => {
                let d = self.rng.below(34);
                Self::b(|b| {
                    let d = b.constant(Scalar::U32, d);
                    b.binary(BinaryOp::Shl, a, d)
                })
            }
            10 => Self::b(|b| b.binary(BinaryOp::Mul, a, c)),
            11 => Self::b(|b| b.binary(BinaryOp::Min, a, c)),
            12 => Self::b(|b| {
                let t = b.binary(BinaryOp::Lt, a, c);
                b.select(t, a, c)
            }),
            _ => Self::b(|b| b.binary(BinaryOp::Div, a, c)),
        };
        self.push(v);
    }
    fn block(&mut self, depth: u32, loops: u32) {
        self.pool.push(vec![]);
        for _ in 0..2 + self.rng.below(7) {
            if self.statements == 0 {
                break;
            }
            self.statements -= 1;
            match self.rng.below(20) {
                0..=7 => self.expression(),
                8..=10 => {
                    let (x, i) = (self.rng.below(self.buffers as u64) as u32, self.pick());
                    let v = Self::b(|b| b.load(x, i, 0, Scalar::U32));
                    self.push(v);
                }
                11 | 12 => {
                    let (x, i, v) = (self.rng.below(self.buffers as u64) as u32, self.pick(), self.pick());
                    Self::b(|b| b.store(x, i, 0, v));
                }
                13 => {
                    let (x, i, v) = (self.rng.below(self.buffers as u64) as u32, self.pick(), self.pick());
                    let v = Self::b(|b| b.atomic(AtomicOp::Add, x, i, 0, v));
                    self.push(v);
                }
                14 => {
                    let (x, i, v) =
                        (self.arrays[self.rng.below(self.arrays.len() as u64) as usize], self.pick(), self.pick());
                    if self.rng.below(2) == 0 {
                        Self::b(|b| b.store_element(x, i, v));
                    } else {
                        let v = Self::b(|b| b.load_element(x, i));
                        self.push(v);
                    }
                }
                15 => {
                    let l = self.locals[self.rng.below(self.locals.len() as u64) as usize];
                    let v = self.pick();
                    if self.rng.below(2) == 0 {
                        Self::b(|b| b.push(Statement::StoreLocal(l, v)));
                    } else {
                        let v = Self::b(|b| b.compute(Operation::LoadLocal(l)));
                        self.push(v);
                    }
                }
                16 if depth < 4 => {
                    let (a, c) = (self.pick(), self.pick());
                    let t = Self::b(|b| {
                        let t = b.binary(BinaryOp::Lt, a, c);
                        b.open();
                        t
                    });
                    self.block(depth + 1, loops);
                    if self.rng.below(5) == 0 {
                        let s = if loops > 0 {
                            [Statement::Continue, Statement::Break, Statement::Return][self.rng.below(3) as usize]
                                .clone()
                        } else {
                            Statement::Return
                        };
                        Self::b(|b| b.exit(s));
                    }
                    let then = Self::b(|b| {
                        let t = b.close().0;
                        b.open();
                        t
                    });
                    self.block(depth + 1, loops);
                    Self::b(|b| {
                        let e = b.close().0;
                        b.push(Statement::If(t, then, e));
                    });
                }
                17..=19 if depth < 4 => {
                    let start = if self.rng.below(2) == 0 { self.constant() } else { self.pick() };
                    let n = self.rng.below(7);
                    let end = match self.rng.below(6) {
                        0 => self.pick(),
                        _ => Self::b(|b| {
                            let n = b.constant(Scalar::U32, n);
                            b.binary(BinaryOp::Add, start, n)
                        }),
                    };
                    let r = Self::b(|b| Repeat::counted(b, start, end, &mut []));
                    self.pool.push(vec![r.counter()]);
                    self.block(depth + 1, loops + 1);
                    self.pool.pop();
                    Self::b(|b| r.finish(b, &mut []));
                }
                _ => self.expression(),
            }
        }
        self.pool.pop();
    }
    fn kernel(seed: u64) -> Kernel {
        Builder::record(|| {
            let mut g = Gen {
                rng: Rng(seed),
                pool: vec![vec![]],
                buffers: 2,
                values: 4,
                arrays: vec![],
                locals: vec![],
                statements: 45,
            };
            for _ in 0..g.buffers {
                Self::b(|b| b.parameter(Parameter::Buffer { stride: 4, writable: true }));
            }
            for _ in 0..g.values {
                let v = Self::b(|b| {
                    let p = b.parameter(Parameter::Value(Scalar::U32));
                    b.compute(Operation::Parameter(p))
                });
                g.push(v);
            }
            let i = Self::b(|b| b.compute(Operation::Id(Axis::X)));
            g.push(i);
            g.push(i);
            for n in [8, 5] {
                let a = Self::b(|b| b.array(Scalar::U32, n));
                g.arrays.push(a);
            }
            for _ in 0..2 {
                let l = Self::b(|b| b.local(Scalar::U32));
                let v = g.pick();
                Self::b(|b| b.push(Statement::StoreLocal(l, v)));
                Self::b(|b| b.push(Statement::StoreLocal(l, v)));
                g.locals.push(l);
            }
            g.block(0, 0);
        })
    }
}

#[test]
fn divided_loops_do_the_same() {
    let seeds: Vec<u64> =
        std::env::var("SEEDS").unwrap_or("0..3000".into()).split("..").map(|n| n.parse().unwrap()).collect();
    let (mut total, mut unchecked, mut fuel) = (0u64, 0u64, 0u64);
    for seed in seeds[0]..seeds[1] {
        let mut plain = Gen::kernel(seed);
        let target = Target::processor();
        Validator::check(&plain, &target).expect("valid");
        Rows::lower(&mut plain);
        let mut divided = plain.clone();
        Loops::split(&mut divided);
        Validator::check(&divided, &target).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let mut lowered = divided.clone();
        Checks::lower(&mut lowered);
        Tidy::run(&mut lowered);
        Validator::check(&lowered, &target).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let mut rng = Rng(!seed);
        for _ in 0..12 {
            let mut params: Vec<u64> = (0..2)
                .map(|_| match rng.below(4) {
                    0 => rng.below(12),
                    _ => rng.edge() as u64,
                })
                .collect();
            params.extend((0..4).map(|_| if rng.below(3) == 0 { rng.small() as u64 } else { rng.edge() as u64 }));
            let start = if rng.below(3) == 0 { rng.edge() as u64 } else { rng.below(4) };
            let row = [start, (start + rng.below(14)).min(u32::MAX as u64)];
            let run = |kernel: &Kernel, strict: bool| {
                let mut m = Machine {
                    kernel,
                    values: vec![0; kernel.types.len()],
                    locals: vec![0; kernel.locals.len()],
                    params: params.clone(),
                    memory: HashMap::new(),
                    arrays: HashMap::new(),
                    events: vec![],
                    row,
                    fuel: 6_000,
                    unchecked: 0,
                    depth: 0,
                    strict,
                };
                let f = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.block(&kernel.body)));
                let f = f.unwrap_or_else(|_| panic!("seed {seed} params {params:?} row {row:?}"));
                let done = !matches!(f, Flow::Fuel);
                (done, m.events, m.memory, m.unchecked)
            };
            let a = run(&plain, true);
            let b = run(&divided, true);
            let c = run(&lowered, false);
            if !(a.0 && b.0 && c.0) {
                fuel += 1;
                continue;
            }
            total += a.1.len() as u64;
            unchecked += b.3 as u64;
            assert!(a.1 == b.1, "seed {seed}: the divided kernel does something else: {params:?} {row:?}");
            assert!(a.2 == c.2, "seed {seed}: the lowered kernel does something else: {params:?} {row:?}");
        }
    }
    println!("{total} accesses, {unchecked} unchecked, {fuel} without end");
}
