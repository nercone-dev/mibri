//! Numbers that look random and are the same in every run.

/// xorshift64*
#[derive(Clone, Debug)]
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self((seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    /// A number of 64 bits.
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, end: u32) -> u32 {
        ((self.bits() >> 32) % end as u64) as u32
    }

    /// Whether something happens that does so once in `n` times.
    pub fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }

    /// From 0 to 1, without 1.
    pub fn fraction(&mut self) -> f32 {
        self.below(1 << 24) as f32 / (1 << 24) as f32
    }

    pub fn pick<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.below(list.len() as u32) as usize]
    }

    /// The same list for each length, made of numbers of 64 bits.
    pub fn list<T>(count: usize, mut make: impl FnMut(u64) -> T) -> Vec<T> {
        let mut random = Self::new(0);
        (0..count).map(|_| make(random.bits())).collect()
    }
}
