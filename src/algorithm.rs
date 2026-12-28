//! Ready-made parallel algorithms. Each is a description of what to do that
//! records its kernels into a list of commands.

mod luma;
mod matmul;
mod reduce;
mod run_length;
mod scan;
mod sort;

pub use luma::{Luma, PixelOrder, over_opaque};
pub use matmul::MatMul;
pub use reduce::Reduce;
pub use run_length::RunLength;
pub use scan::Scan;
pub use sort::{Sort, SortKey};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{BinaryOp, CompareOp};
use crate::kernel::{Element, Expr, Flow, Group, Local, Number, Subgroup, Variable};

/// How [`Reduce`] and [`Scan`] put two elements together. Integers wrap. The
/// order of the elements is not kept, so sums and products of floats are
/// rounded differently from device to device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Operation {
    /// All added up. Without elements, zero.
    Sum,
    /// All multiplied. Without elements, one.
    Product,
    /// NaN counts as nothing.
    Min,
    /// NaN counts as nothing.
    Max,
}

impl Operation {
    /// What changes nothing when put together with something else.
    pub fn identity<T: Number>(self) -> T {
        T::from_f64(match self {
            Self::Sum => 0.0,
            Self::Product => 1.0,
            Self::Min => f64::INFINITY,
            Self::Max => f64::NEG_INFINITY,
        })
    }

    /// Puts two values together inside a kernel.
    pub fn combine<T: Number>(self, a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(
            match self {
                Self::Sum => BinaryOp::Add,
                Self::Product => BinaryOp::Mul,
                Self::Min => BinaryOp::Min,
                Self::Max => BinaryOp::Max,
            },
            b,
        )
    }

    /// Puts the values of all lanes together.
    pub fn reduce_subgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        match self {
            Self::Sum => Subgroup::add(value),
            Self::Product => Subgroup::mul(value),
            Self::Min => Subgroup::min(value),
            Self::Max => Subgroup::max(value),
        }
    }

    /// Puts the values of all lower lanes together.
    pub fn scan_subgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        if self == Self::Sum {
            return Subgroup::exclusive_add(value);
        }
        let (lane, size) = (Subgroup::lane(), Subgroup::size());
        let below = |value: Expr<T>, distance: u32| {
            let source = Subgroup::shuffle(value, (lane - distance) & (size - 1));
            lane.compare(CompareOp::Ge, distance).select::<T>(source, self.identity::<T>())
        };
        let steps = (0..size.ilog2()).map(|step| 1u32 << step);
        steps.fold(below(value, 1), |value, distance| self.combine(value, below(value, distance)))
    }

    /// Puts the values of all lower invocations of the workgroup together. A
    /// barrier: every invocation must get here.
    pub fn scan_workgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        let [scanned] = self.scan_workgroup_all([value]);
        scanned
    }

    /// [`scan_workgroup`](Self::scan_workgroup) for several values at a time.
    pub fn scan_workgroup_all<T: Number, const N: usize>(self, values: [Expr<T>; N]) -> [Expr<T>; N] {
        let below = values.map(|value| self.scan_subgroup(value));
        let subgroups = Local::size().iter().product::<u32>().div_ceil(Subgroup::size());
        if subgroups == 1 {
            return below;
        }
        let count = N as u32;
        let totals = Group::shared::<T>(subgroups * count);
        let own = Subgroup::id() * count;
        Flow::if_then(Subgroup::lane().compare(CompareOp::Eq, Subgroup::size() - 1), || {
            for (n, (value, below)) in (0..count).zip(values.iter().zip(&below)) {
                totals.at(own + n).set(self.combine(*below, *value));
            }
        });
        Group::barrier();
        let sums = [(); N].map(|()| Flow::variable(self.identity::<T>().constant()));
        Flow::for_each(Flow::range::<u32>(0, Subgroup::id()), |subgroup: Expr<u32>| {
            for (n, sum) in (0..count).zip(&sums) {
                sum.set(self.combine(sum.get(), totals.at(subgroup * count + n).get()));
            }
        });
        std::array::from_fn(|n| self.combine(sums[n].get(), below[n]))
    }
}

/// Lengths these algorithms can index with 32 bits.
struct Length;

impl Length {
    fn of<T: Element>(buffer: &Buffer<T>) -> Result<u32> {
        match u32::try_from(buffer.len()) {
            Ok(length) if length <= 1 << 31 => Ok(length),
            _ => Err(Error::Invalid("the algorithms take at most 2^31 elements".to_owned())),
        }
    }

    fn scratch<T: Element>(device: &Device, length: u32) -> Result<Buffer<T>> {
        let memory = device.scratch(length as u64 * size_of::<T>() as u64)?;
        Ok(Buffer::from_memory(device, memory, length as usize))
    }
}

/// Blocks for processors. One thread is good at a long piece of memory, and at
/// taking one step after the other: there, a workgroup is a single subgroup, or
/// a single invocation, which goes through many elements.
struct Long;

impl Long {
    /// Elements of a block: enough to be worth starting, few enough to stay in
    /// a cache and to be shared evenly between threads.
    const BLOCK: u32 = 1 << 15;

    fn suits(device: &Device) -> bool {
        device.backend().target().long_loops
    }
}

type Digits = [(Expr<u32>, Expr<bool>); Sort::ITEMS as usize];
