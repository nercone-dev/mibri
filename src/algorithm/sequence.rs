use crate::device::{Buffer, Device, Invocation, Resource};
use crate::error::{Error, Result};
use crate::kernel::{Expr, Number, View};

/// A number for each index, which kernels compute: what [`super::Reduce`] and
/// [`super::Histogram`] go through.
///
/// A buffer of numbers is one. Others make their numbers from buffers, as
/// [`Products`] does, so that nothing has to hold them.
pub trait Sequence: Resource + 'static {
    type Item: Number;

    fn device(&self) -> &Device;

    /// How many numbers there are.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The length as kernels count it, which is below 2^32.
    fn count(&self) -> Result<u32> {
        let length = self.len();
        u32::try_from(length)
            .map_err(|_| Error::Invalid(format!("kernels count no {length} numbers: at most {}", u32::MAX)))
    }

    /// The number at `index`, which is below [`Sequence::len`], in a kernel.
    fn get(source: &Self::Read, index: Expr<u32>) -> Expr<Self::Item>;
}

impl<T: Number> Sequence for Buffer<T> {
    type Item = T;

    fn device(&self) -> &Device {
        Buffer::device(self)
    }

    fn len(&self) -> usize {
        Buffer::len(self)
    }

    fn get(source: &View<T>, index: Expr<u32>) -> Expr<T> {
        source.get(index)
    }
}

/// The products of the elements of two buffers, as many as the shorter one has.
///
/// ```
/// use mibri::algorithm::{Products, Reduce};
///
/// let device = mibri::Device::new()?;
/// let a = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
/// let b = device.buffer_from(&[4.0f32, 5.0, 6.0])?;
/// assert_eq!(Reduce::sum(&Products(a, b))?, 32.0);
/// # Ok::<(), mibri::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Products<T>(pub Buffer<T>, pub Buffer<T>);

impl<T: Number> Resource for Products<T> {
    type Read = (View<T>, View<T>);
    /// Products are only read.
    type Write = Self::Read;

    fn pass(&self, invocation: Invocation, _: bool) -> Invocation {
        invocation.read(&self.0).read(&self.1)
    }

    fn read() -> Self::Read {
        (View::parameter(), View::parameter())
    }

    fn write() -> Self::Write {
        Self::read()
    }
}

impl<T: Number> Sequence for Products<T> {
    type Item = T;

    fn device(&self) -> &Device {
        self.0.device()
    }

    fn len(&self) -> usize {
        self.0.len().min(self.1.len())
    }

    fn get((a, b): &Self::Read, index: Expr<u32>) -> Expr<T> {
        a.get(index) * b.get(index)
    }
}
