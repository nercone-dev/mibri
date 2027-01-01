use super::{Expr, Lift, Merge, Primitive};
use crate::ir::{Scalar, Value};

/// A type that buffers hold and kernels take: a number, a vector, or a structure
/// with `#[derive(KernelType)]`.
///
/// # Safety
///
/// - Every pattern of bits is a value, and the type has no padding.
/// - `layout` names every scalar of the type with its offset in bytes, in the
///   order in which `Value` visits its scalars ([`Merge::each`]).
pub unsafe trait KernelType: Copy + Send + Sync + 'static {
    /// What a value of this type is inside of a kernel.
    type Value: Merge;

    /// Calls `visit` with the offset and type of each scalar, where the value
    /// starts at `offset`.
    fn layout(offset: u32, visit: &mut dyn FnMut(u32, Scalar));
}

/// The scalars that a [`KernelType`] is made of.
#[derive(Debug)]
pub struct Layout;

impl Layout {
    /// The offset and type of each scalar.
    pub fn of<T: KernelType>() -> Vec<(u32, Scalar)> {
        let mut scalars = Vec::new();
        T::layout(0, &mut |offset, scalar| scalars.push((offset, scalar)));
        scalars
    }

    /// The size of an element in a buffer.
    pub const fn stride<T: KernelType>() -> u32 {
        assert!(size_of::<T>() <= u32::MAX as usize, "an element has less than 4 GiB");
        size_of::<T>() as u32
    }

    /// The bits of each scalar of a value of the host.
    pub fn bits<T: KernelType>(value: &T) -> Vec<u64> {
        // SAFETY: a `KernelType` has no padding, so all of its bytes are initialized.
        let bytes = unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
        let scalars = Self::of::<T>().into_iter();
        scalars.map(|(offset, scalar)| Self::read(&bytes[offset as usize..][..scalar.bytes() as usize])).collect()
    }

    /// The number that up to eight bytes are, in the byte order of the host.
    pub fn read(bytes: &[u8]) -> u64 {
        let mut raw = [0; 8];
        if cfg!(target_endian = "little") {
            raw[..bytes.len()].copy_from_slice(bytes);
        } else {
            raw[8 - bytes.len()..].copy_from_slice(bytes);
        }
        u64::from_ne_bytes(raw)
    }

    /// A value of a kernel that is made of `scalars`.
    pub fn value<T: KernelType>(scalars: impl IntoIterator<Item = Value>) -> T::Value {
        let mut scalars = scalars.into_iter();
        let mut value = T::Value::dead();
        value.each(&mut |scalar| *scalar = scalars.next().expect("a value has as many scalars as its layout"));
        value
    }

    /// The scalars of a value of a kernel.
    pub fn scalars(value: &mut dyn Merge) -> Vec<Value> {
        let mut scalars = Vec::new();
        value.each(&mut |scalar| scalars.push(*scalar));
        scalars
    }
}

macro_rules! number {
    ($($type:ident)*) => {$(
        // SAFETY: numbers take every pattern of bits, and are one scalar.
        unsafe impl KernelType for $type {
            type Value = Expr<$type>;

            fn layout(offset: u32, visit: &mut dyn FnMut(u32, Scalar)) {
                visit(offset, <$type as Primitive>::SCALAR);
            }
        }
    )*};
}

number!(u8 u16 u32 u64 i8 i16 i32 i64 f32 f64);

impl<T: KernelType> Lift for T {
    type Kernel = T::Value;

    /// The value as constants.
    fn lift(self) -> T::Value {
        let scalars = Layout::of::<T>().into_iter().zip(Layout::bits(&self));
        let constants =
            scalars.map(|((_, scalar), bits)| crate::ir::Builder::with(|builder| builder.constant(scalar, bits)));
        Layout::value::<T>(constants.collect::<Vec<_>>())
    }
}
