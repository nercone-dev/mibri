//! Atomic numbers of 64 bits, on every processor.

cfg_select! {
    target_has_atomic = "64" => {
        pub(crate) use std::sync::atomic::AtomicU64;
    }
    _ => {
        use crate::device::Lock;
        use std::sync::Mutex;
        use std::sync::atomic::Ordering;

        /// What the standard library has under this name, for processors
        /// without atomic operations of 64 bits. All of them have one order.
        #[derive(Default)]
        pub(crate) struct AtomicU64(Mutex<u64>);

        #[allow(dead_code)]
        impl AtomicU64 {
            pub const fn new(value: u64) -> Self {
                Self(Mutex::new(value))
            }

            fn change(&self, change: impl FnOnce(u64) -> u64) -> u64 {
                let mut value = Lock::get(&self.0);
                let new = change(*value);
                std::mem::replace(&mut value, new)
            }

            pub fn load(&self, _order: Ordering) -> u64 {
                *Lock::get(&self.0)
            }

            pub fn store(&self, value: u64, _order: Ordering) {
                *Lock::get(&self.0) = value;
            }

            pub fn fetch_add(&self, value: u64, _order: Ordering) -> u64 {
                self.change(|old| old.wrapping_add(value))
            }

            pub fn fetch_sub(&self, value: u64, _order: Ordering) -> u64 {
                self.change(|old| old.wrapping_sub(value))
            }

            pub fn fetch_max(&self, value: u64, _order: Ordering) -> u64 {
                self.change(|old| old.max(value))
            }

            pub fn compare_exchange_weak(
                &self,
                current: u64,
                new: u64,
                _success: Ordering,
                _failure: Ordering,
            ) -> Result<u64, u64> {
                let old = self.change(|old| if old == current { new } else { old });
                if old == current { Ok(old) } else { Err(old) }
            }
        }
    }
}
