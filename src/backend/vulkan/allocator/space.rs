//! Dividing a range of numbers, such as the bytes of a block of memory.

use std::collections::{BTreeMap, BTreeSet};

/// The free parts of something that is divided, such as a block of memory. They
/// never touch each other.
#[derive(Debug)]
pub(super) struct Space {
    pub(super) size: u64,
    /// The ends of free parts, by their starts.
    free: BTreeMap<u64, u64>,
    /// The same parts as lengths and starts, the smallest first.
    by_length: BTreeSet<(u64, u64)>,
}

impl Space {
    pub(super) fn new(size: u64) -> Self {
        Self { size, free: BTreeMap::from([(0, size)]), by_length: BTreeSet::from([(size, 0)]) }
    }

    fn insert(&mut self, start: u64, end: u64) {
        self.free.insert(start, end);
        self.by_length.insert((end - start, start));
    }

    /// Takes a free part out, and gives its end.
    fn remove(&mut self, start: u64) -> Option<u64> {
        let end = self.free.remove(&start)?;
        self.by_length.remove(&(end - start, start));
        Some(end)
    }

    /// Takes the smallest part that is large enough, and gives its start.
    /// `alignment` is a power of two.
    pub(super) fn take(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let fits = |(length, start): &(u64, u64)| {
            let aligned = start.checked_next_multiple_of(alignment)?;
            let end = start + length;
            (aligned.checked_add(size)? <= end).then_some((*start, aligned, end))
        };
        let (start, aligned, end) = self.by_length.range((size, 0)..).find_map(fits)?;
        self.remove(start);
        if start < aligned {
            self.insert(start, aligned);
        }
        if aligned + size < end {
            self.insert(aligned + size, end);
        }
        Some(aligned)
    }

    /// Gives back what was taken, together with the free parts beside it.
    pub(super) fn give(&mut self, start: u64, size: u64) {
        let (mut start, mut end) = (start, start + size);
        if let Some((before, _)) = self.free.range(..start).next_back().filter(|(_, last)| **last == start) {
            start = *before;
            self.remove(start);
        }
        if let Some(last) = self.remove(end) {
            end = last;
        }
        self.insert(start, end);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&self.size)
    }
}

#[cfg(test)]
mod tests {
    use super::Space;
    use std::collections::BTreeSet;

    #[test]
    fn parts_never_overlap_and_come_back() {
        let mut space = Space::new(1 << 16);
        let mut taken: Vec<(u64, u64)> = Vec::new();
        let mut random = 1u64;
        for _ in 0..20_000 {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            if random >> 63 == 0 && !taken.is_empty() {
                let (start, size) = taken.swap_remove((random >> 33) as usize % taken.len());
                space.give(start, size);
                continue;
            }
            let (size, alignment) = ((random >> 40) % 3000 + 1, 1 << ((random >> 20) % 9));
            let Some(start) = space.take(size, alignment) else { continue };
            assert!(start.is_multiple_of(alignment) && start + size <= 1 << 16);
            assert!(taken.iter().all(|(other, length)| start + size <= *other || other + length <= start));
            let parts: BTreeSet<_> = space.free.iter().map(|(start, end)| (end - start, *start)).collect();
            assert_eq!(space.by_length, parts);
            taken.push((start, size));
        }
        assert!(!taken.is_empty() && !space.is_empty());
        taken.into_iter().for_each(|(start, size)| space.give(start, size));
        assert!(space.is_empty());
        assert_eq!(space.take(1 << 16, 1), Some(0));
        assert_eq!(space.take(1, 1), None);
    }
}
