//! One number from many.

use super::{Length, Long, Operation};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::Device;
use crate::error::Result;
use crate::kernel::{Flow, Group, Language, Local, Number, Subgroup, Variable};
use mibri_macros::kernel;

/// Puts all elements of a buffer together into one.
///
/// ```no_run
/// # fn main() -> mibri::Result<()> {
/// use mibri::algorithm::{Operation, Reduce};
/// let device = mibri::Device::new()?;
/// let numbers = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
/// let sum = device.buffer::<f32>(1)?;
/// let mut commands = device.commands();
/// Reduce::new(Operation::Sum).record(&mut commands, &numbers, &sum)?;
/// commands.submit()?;
/// assert_eq!(sum.read()?, [6.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reduce {
    /// How two elements become one.
    pub operation: Operation,
}

impl Reduce {
    pub(super) const WORKGROUP: u32 = 256;
    /// Elements each invocation takes.
    const ITEMS: u32 = 16;

    /// A reduction with this operation.
    pub const fn new(operation: Operation) -> Self {
        Self { operation }
    }

    /// Writes the result to the first element of `output`.
    pub fn record<T: Number>(&self, commands: &mut Commands, input: &Buffer<T>, output: &Buffer<T>) -> Result<()> {
        let device = commands.device().clone();
        let mut input = input.clone();
        commands.together(|commands| {
            loop {
                let blocks = Length::of(&input)?.div_ceil(Self::reach(&device, Self::ITEMS));
                let last = blocks == 1;
                let results = if last { output.slice(..1) } else { Length::scratch(&device, blocks)? };
                Self::blocks(commands, self.operation, Self::ITEMS, &input, &results)?;
                if last {
                    return Ok(());
                }
                input = results;
            }
        })
    }

    /// Elements that a block has, if an invocation takes `items`.
    pub(super) fn reach(device: &Device, items: u32) -> u32 {
        if Long::suits(device) { Long::BLOCK } else { Self::WORKGROUP * items }
    }

    /// Writes one element for each block, see [`reach`](Self::reach).
    pub(super) fn blocks<T: Number>(
        commands: &mut Commands,
        operation: Operation,
        items: u32,
        input: &Buffer<T>,
        output: &Buffer<T>,
    ) -> Result<()> {
        let device = commands.device();
        let groups = Length::of(input)?.div_ceil(Self::reach(device, items));
        let kernel = if Long::suits(device) {
            Self::long_block(device.info().subgroup_size, operation, input, output)
        } else {
            Self::block(operation, items, input, output)
        };
        commands.dispatch(kernel, Dispatch::Groups([groups, 1, 1]))?;
        Ok(())
    }

    #[kernel(workgroup = lanes)]
    fn long_block<T: Number>(#[constant] lanes: u32, #[constant] operation: Operation, input: &[T], output: &mut [T]) {
        let first = Group::id().x * Long::BLOCK;
        let end = input.len().min(first + Long::BLOCK);
        let nothing = operation.identity::<T>().constant();
        // Several sums at a time, because each has to wait for itself.
        let sums = [0u32, 1, 2, 3].map(|_| Flow::variable(nothing));
        let totals = [0u32, 1, 2, 3].map(|_| Flow::variable(nothing));
        let row = lanes * 4;
        let whole = (end - first) / row;
        for step in 0..whole {
            #[unroll]
            for (i, sum) in (0u32..).zip(sums) {
                let at = first + step * row + i * lanes + Subgroup::lane();
                // SAFETY: `whole` counts only complete rows of four subgroups.
                // A block ends at or below 2^31.
                let next = unsafe { Language::unchecked(|| input[at]) };
                sum.set(operation.combine(sum.get(), next));
            }
            // As few after each other as an invocation of `block` takes: a
            // small float is lost in a large sum.
            if host!(T::SCALAR.is_float()) && step % Reduce::ITEMS == Reduce::ITEMS - 1 {
                #[unroll]
                for (sum, total) in sums.into_iter().zip(totals) {
                    total.set(operation.combine(total.get(), sum.get()));
                    sum.set(nothing);
                }
            }
        }
        let mut rest = nothing;
        for at in (first + whole * row)..end {
            // The same in all lanes, and counted in one.
            let next = input[at];
            rest = operation.combine(rest, (Subgroup::lane() == 0).select::<T>(next, nothing));
        }
        let mut all = rest;
        #[unroll]
        for (sum, total) in sums.into_iter().zip(totals) {
            all = operation.combine(all, operation.combine(total.get(), sum.get()));
        }
        output[Group::id().x] = operation.reduce_subgroup(all);
    }

    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn block<T: Number>(#[constant] operation: Operation, #[constant] items: u32, input: &[T], output: &mut [T]) {
        let local = Local::index();
        let size = Reduce::WORKGROUP;
        let first = Group::id().x * (size * items);
        let nothing = operation.identity::<T>().constant();
        let mut value = nothing;
        #[unroll]
        for item in 0..items {
            let at = first + item * size + local;
            let next = if at < input.len() { input[at] } else { nothing };
            value = operation.combine(value, next);
        }
        let part = operation.reduce_subgroup(value);
        let parts = Group::shared::<T>(size.div_ceil(Subgroup::size()));
        if Subgroup::lane() == 0 {
            parts[Subgroup::id()] = part;
        }
        Group::barrier();
        if local == 0 {
            let mut all = nothing;
            for i in 0..Subgroup::count() {
                all = operation.combine(all, parts[i]);
            }
            output[Group::id().x] = all;
        }
    }
}
