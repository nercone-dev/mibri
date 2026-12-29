//! Running sums.

use super::reduce::Reduce;
use super::{Length, LongLoops, Operation};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::error::{Error, Result};
use crate::kernel::{Flow, Group, Language, Local, Number, Variable};
use mibri_macros::kernel;

/// Replaces each element by all elements up to it put together: a running sum
/// for [`Operation::Sum`].
///
/// Blocks are reduced, their results scanned, and then the elements of each
/// block, which takes any order of workgroups. Scans that go over the data
/// only once need workgroups to wait for each other, which not every device
/// promises to finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    /// How two elements become one.
    pub operation: Operation,
    /// Whether an element counts for its own result.
    pub inclusive: bool,
}

impl Scan {
    /// Elements each invocation takes.
    const ITEMS: u32 = 4;
    /// Elements a processor adds up before it adds them to the others.
    const RUN: u32 = 64;

    /// Each result includes the element at its own place.
    pub const fn inclusive(operation: Operation) -> Self {
        Self { operation, inclusive: true }
    }

    /// Each result is made of the elements before its place only.
    pub const fn exclusive(operation: Operation) -> Self {
        Self { operation, inclusive: false }
    }

    /// `output` must be as long as `input`, and may be the same buffer, but not
    /// another part of it that has elements in common.
    pub fn record<T: Number>(&self, commands: &mut Commands, input: &Buffer<T>, output: &Buffer<T>) -> Result<()> {
        let length = Length::of(input)?;
        if output.len() != input.len() {
            return Err(Error::Invalid("the output of a scan is as long as its input".to_owned()));
        }
        if input.overlaps(output) && input.pointer().address() != output.pointer().address() {
            return Err(Error::Invalid("a scan cannot be written over another part of its input".to_owned()));
        }
        let blocks = length.div_ceil(LongLoops::block_or(commands.device(), Reduce::WORKGROUP * Self::ITEMS));
        let single = blocks == 1;
        commands.together(|commands| {
            let before = if single {
                // Not read: nothing is before the only block.
                input.clone()
            } else {
                let before = Buffer::<T>::scratch(input.device(), blocks)?;
                Reduce::blocks(commands, self.operation, Self::ITEMS, input, &before)?;
                Self::exclusive(self.operation).record(commands, &before, &before)?;
                before
            };
            let kernel = if LongLoops::suit(input.device()) {
                Self::long_block(self.operation, self.inclusive, single, input, &before, output)
            } else {
                Self::block(self.operation, self.inclusive, single, input, &before, output)
            };
            commands.dispatch(kernel, Dispatch::Groups([blocks, 1, 1]))?;
            Ok(())
        })
    }
}

// Kernels for GPUs.
impl Scan {
    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn block<T: Number>(
        #[constant] operation: Operation,
        #[constant] inclusive: bool,
        #[constant] single: bool,
        input: &[T],
        before: &[T],
        output: &mut [T],
    ) {
        let items = Scan::ITEMS;
        let first = (Group::id().x * Reduce::WORKGROUP + Local::index()) * items;
        let nothing = operation.identity::<T>().constant();
        let own = [(); Scan::ITEMS as usize].map(|_| Flow::variable(nothing));
        let mut sum = nothing;
        #[unroll]
        for (item, slot) in (0u32..).zip(own) {
            let at = first + item;
            let next = if at < input.len() { input[at] } else { nothing };
            slot.set(next);
            sum = operation.combine(sum, next);
        }
        let mut running = operation.scan_workgroup(sum);
        if !single {
            running = operation.combine(before[Group::id().x], running);
        }
        #[unroll]
        for (item, slot) in (0u32..).zip(own) {
            let at = first + item;
            let next = operation.combine(running, slot.get());
            if at < output.len() {
                output[at] = if inclusive { next } else { running };
            }
            running = next;
        }
    }
}

// Kernels for processors.
impl Scan {
    #[kernel(workgroup = 1)]
    fn long_block<T: Number>(
        #[constant] operation: Operation,
        #[constant] inclusive: bool,
        #[constant] single: bool,
        input: &[T],
        before: &[T],
        output: &mut [T],
    ) {
        let first = Group::id().x * LongLoops::BLOCK;
        let end = input.len().min(first + LongLoops::BLOCK);
        let nothing = operation.identity::<T>().constant();
        let start = if single { nothing } else { before[Group::id().x] };
        // Integer arithmetic is associative, even when wrapping. Carry
        // the prefix through the loop without a second sum per element.
        if host!(T::SCALAR.is_integer()) {
            let mut running = start;
            // SAFETY: record checks equal lengths and end <= input.len().
            // The block starts below 2^31 and cannot wrap.
            unsafe {
                Language::unchecked(|| {
                    for at in first..end {
                        let next = operation.combine(running, input[at]);
                        output[at] = if inclusive { next } else { running };
                        running = next;
                    }
                });
            }
            return;
        }
        // Sums of short runs and of the runs before them, because a small float
        // is lost in a large sum: one by one, many of them would be.
        let mut done = nothing;
        for run in 0..(end - first).div_ceil(Scan::RUN) {
            let from = first + run * Scan::RUN;
            let base = operation.combine(start, done);
            let mut running = nothing;
            for at in from..end.min(from + Scan::RUN) {
                let next = operation.combine(running, input[at]);
                output[at] = operation.combine(base, if inclusive { next } else { running });
                running = next;
            }
            done = operation.combine(done, running);
        }
    }
}
