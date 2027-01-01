use super::{Access, Block, Kernel, Operation, Parameter, Statement, Value};
use std::fmt;

/// SHA-256 (FIPS 180-4).
///
/// Numbers go in with a fixed size and byte order, so that the machine that builds
/// a program need not be like the one that runs it.
#[derive(Clone, Debug)]
pub struct Digest {
    state: [u32; 8],
    block: [u8; 64],
    /// The bytes of `block` that are filled.
    filled: usize,
    /// The bytes written in all.
    length: u64,
}

impl Default for Digest {
    fn default() -> Self {
        Self::new()
    }
}

impl Digest {
    const INITIAL: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

    #[rustfmt::skip]
    const ROUNDS: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub const fn new() -> Self {
        Self { state: Self::INITIAL, block: [0; 64], filled: 0, length: 0 }
    }

    fn compress(&mut self) {
        let mut words = [0u32; 64];
        for (word, bytes) in words.iter_mut().zip(self.block.as_chunks().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let low = words[i - 15].rotate_right(7) ^ words[i - 15].rotate_right(18) ^ (words[i - 15] >> 3);
            let high = words[i - 2].rotate_right(17) ^ words[i - 2].rotate_right(19) ^ (words[i - 2] >> 10);
            words[i] = words[i - 16].wrapping_add(low).wrapping_add(words[i - 7]).wrapping_add(high);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (word, round) in words.iter().zip(Self::ROUNDS) {
            let sum = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let first = h.wrapping_add(sum).wrapping_add(choice).wrapping_add(round).wrapping_add(*word);
            let sum = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let second = sum.wrapping_add(majority);
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(first), c, b, a, first.wrapping_add(second));
        }
        for (state, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *state = state.wrapping_add(value);
        }
    }

    pub fn write(&mut self, mut bytes: &[u8]) {
        self.length += bytes.len() as u64;
        while !bytes.is_empty() {
            let count = bytes.len().min(64 - self.filled);
            self.block[self.filled..self.filled + count].copy_from_slice(&bytes[..count]);
            self.filled += count;
            bytes = &bytes[count..];
            if self.filled == 64 {
                self.compress();
                self.filled = 0;
            }
        }
    }

    pub fn write_u8(&mut self, value: u8) {
        self.write(&[value]);
    }

    pub fn write_u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    pub fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    /// Bytes with their number, so that two runs of them cannot be divided in
    /// another way and give the same.
    pub fn write_run(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.write(bytes);
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.length.wrapping_mul(8);
        self.write(&[0x80]);
        while self.filled != 56 {
            self.write(&[0]);
        }
        self.write(&bits.to_be_bytes());
        let mut out = [0; 32];
        for (bytes, state) in out.as_chunks_mut().0.iter_mut().zip(self.state) {
            *bytes = state.to_be_bytes();
        }
        out
    }
}

/// What a kernel that was compiled before is found by: a digest of all that it is
/// made of, of what it was compiled to, and of the version of this library.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fingerprint(pub [u8; 32]);

impl Fingerprint {
    /// `format` names what the kernel is compiled to, and for which kind of device.
    pub fn of(kernel: &Kernel, format: &str) -> Self {
        let mut digest = Digest::new();
        digest.write_run(env!("CARGO_PKG_VERSION").as_bytes());
        digest.write_run(format.as_bytes());
        Self::kernel(&mut digest, kernel);
        Self(digest.finish())
    }

    fn kernel(digest: &mut Digest, kernel: &Kernel) {
        digest.write_u8(kernel.shape as u8);
        digest.write_u32(kernel.parameters.len() as u32);
        for parameter in &kernel.parameters {
            match *parameter {
                Parameter::Value(scalar) => digest.write(&[0, scalar as u8]),
                Parameter::Buffer { stride, writable } => {
                    digest.write(&[1, writable as u8]);
                    digest.write_u32(stride);
                }
            }
        }
        digest.write_u32(kernel.types.len() as u32);
        for scalar in &kernel.types {
            digest.write_u8(*scalar as u8);
        }
        digest.write_u32(kernel.locals.len() as u32);
        for scalar in &kernel.locals {
            digest.write_u8(*scalar as u8);
        }
        digest.write_u32(kernel.arrays.len() as u32);
        for (scalar, length) in &kernel.arrays {
            digest.write_u8(*scalar as u8);
            digest.write_u32(*length);
        }
        Self::block(digest, &kernel.body);
    }

    fn block(digest: &mut Digest, block: &Block) {
        digest.write_u32(block.len() as u32);
        for statement in block {
            Self::statement(digest, statement);
        }
    }

    fn values(digest: &mut Digest, values: &[Value]) {
        for value in values {
            digest.write_u32(value.0);
        }
    }

    fn access(digest: &mut Digest, access: &Access) {
        digest.write_u32(access.buffer);
        digest.write_u32(access.index.0);
        digest.write_u32(access.displacement as u32);
        digest.write_u32(access.offset);
        digest.write_u8(access.checked as u8);
    }

    fn statement(digest: &mut Digest, statement: &Statement) {
        match statement {
            Statement::Compute(value, operation) => {
                digest.write_u8(0);
                digest.write_u32(value.0);
                Self::operation(digest, operation);
            }
            Statement::StoreLocal(local, value) => {
                digest.write_u8(1);
                digest.write_u32(local.0);
                digest.write_u32(value.0);
            }
            Statement::StoreElement { array, index, value, checked } => {
                digest.write(&[2, *checked as u8]);
                digest.write_u32(array.0);
                Self::values(digest, &[*index, *value]);
            }
            Statement::Store { access, value } => {
                digest.write_u8(3);
                Self::access(digest, access);
                digest.write_u32(value.0);
            }
            Statement::If(condition, then, otherwise) => {
                digest.write_u8(4);
                digest.write_u32(condition.0);
                Self::block(digest, then);
                Self::block(digest, otherwise);
            }
            Statement::Loop(body) => {
                digest.write_u8(5);
                Self::block(digest, body);
            }
            Statement::For { counter, start, end, body } => {
                digest.write_u8(6);
                Self::values(digest, &[*counter, *start, *end]);
                Self::block(digest, body);
            }
            Statement::Break => digest.write_u8(7),
            Statement::Continue => digest.write_u8(8),
            Statement::Return => digest.write_u8(9),
        }
    }

    fn operation(digest: &mut Digest, operation: &Operation) {
        match *operation {
            Operation::Constant(scalar, bits) => {
                digest.write(&[0, scalar as u8]);
                digest.write_u64(bits);
            }
            Operation::Parameter(parameter) => {
                digest.write_u8(1);
                digest.write_u32(parameter);
            }
            Operation::Length(buffer) => {
                digest.write_u8(2);
                digest.write_u32(buffer);
            }
            Operation::Id(axis) => digest.write(&[3, axis as u8]),
            Operation::Size(axis) => digest.write(&[4, axis as u8]),
            Operation::Bound(bound) => digest.write(&[5, bound as u8]),
            Operation::Unary(op, a) => {
                digest.write(&[6, op as u8]);
                digest.write_u32(a.0);
            }
            Operation::Binary(op, a, b) => {
                digest.write(&[7, op as u8]);
                Self::values(digest, &[a, b]);
            }
            Operation::Select(condition, a, b) => {
                digest.write_u8(8);
                Self::values(digest, &[condition, a, b]);
            }
            Operation::Cast(a, to) => {
                digest.write(&[9, to as u8]);
                digest.write_u32(a.0);
            }
            Operation::Bitcast(a, to) => {
                digest.write(&[10, to as u8]);
                digest.write_u32(a.0);
            }
            Operation::Load { access, scalar, volatile } => {
                digest.write(&[11, scalar as u8, volatile as u8]);
                Self::access(digest, &access);
            }
            Operation::LoadLocal(local) => {
                digest.write_u8(12);
                digest.write_u32(local.0);
            }
            Operation::LoadElement { array, index, checked } => {
                digest.write(&[13, checked as u8]);
                digest.write_u32(array.0);
                digest.write_u32(index.0);
            }
            Operation::Atomic { op, access, value } => {
                digest.write(&[14, op as u8]);
                Self::access(digest, &access);
                digest.write_u32(value.0);
            }
            Operation::CompareExchange { access, expected, new } => {
                digest.write_u8(15);
                Self::access(digest, &access);
                Self::values(digest, &[expected, new]);
            }
        }
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
