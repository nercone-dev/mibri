//! Values that are made once and kept.

use crate::error::Result;
use crate::system::Lock;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Mutex;

/// Hashes the keys of programs, which every dispatch and draw looks up. They
/// come from the program itself, so nobody makes them collide on purpose.
#[derive(Default)]
pub(super) struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, word: u64) {
        // An odd number whose bits have no pattern: the golden ratio.
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u32(&mut self, number: u32) {
        self.add(number as u64);
    }

    fn write_u64(&mut self, number: u64) {
        self.add(number);
    }

    fn write_usize(&mut self, number: usize) {
        self.add(number as u64);
    }

    fn finish(&self) -> u64 {
        // The table looks at the highest and at the lowest bits.
        self.0 ^ (self.0 >> 32)
    }
}

/// Values that are made once for each key and kept, up to a number of them.
pub(super) struct Cache<K, V> {
    /// With the time each was last asked for.
    values: Mutex<(u64, HashMap<K, (u64, V), BuildHasherDefault<KeyHasher>>)>,
    most: usize,
}

impl<K: Clone + Eq + Hash, V: Clone> Cache<K, V> {
    pub(super) fn new(most: usize) -> Self {
        Self { values: Mutex::new((0, HashMap::default())), most: most.max(1) }
    }

    fn find(&self, key: &K) -> Option<V> {
        let (now, values) = &mut *Lock::get(&self.values);
        *now += 1;
        let (used, value) = values.get_mut(key)?;
        *used = *now;
        Some(value.clone())
    }

    /// Keeps a value, in place of the one that nobody asked for the longest if
    /// there are too many. Work that uses that one still has it.
    fn keep(&self, key: K, value: V) {
        let mut values = Lock::get(&self.values);
        let (now, known) = &mut *values;
        let oldest = || known.iter().min_by_key(|(_, (used, _))| *used).map(|(key, _)| key.clone());
        let gone = if known.len() >= self.most && !known.contains_key(&key) { oldest() } else { None };
        let gone = gone.and_then(|key| known.remove(&key));
        let replaced = known.insert(key, (*now, value));
        drop(values);
        // Drivers may take a while to free it.
        drop((gone, replaced));
    }

    /// Made without the lock: two threads may do the same work once, but none
    /// waits for the work of another key.
    pub(super) fn get_or_make(&self, key: &K, make: impl FnOnce() -> Result<V>) -> Result<V> {
        if let Some(value) = self.find(key) {
            return Ok(value);
        }
        let value = make()?;
        self.keep(key.clone(), value.clone());
        Ok(value)
    }
}
