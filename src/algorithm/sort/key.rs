//! The types that can be sorted.

use crate::ir::CompareOp;
use crate::kernel::{Expr, Number};

/// A type [`Sort`](super::Sort) can order.
pub trait SortKey: Number {
    /// The bits of a key.
    const BITS: u32;

    /// Four bits, from `shift` on, of a number that has the order of the keys.
    fn digit(key: Expr<Self>, shift: u32) -> Expr<u32>;
}

macro_rules! sort_keys {
    ($($type:ty, $unsigned:ty, |$bits:ident| $order:expr;)*) => {
        $(
            impl SortKey for $type {
                const BITS: u32 = <$unsigned>::BITS;

                fn digit(key: Expr<Self>, shift: u32) -> Expr<u32> {
                    let $bits = key.bitcast::<$unsigned>();
                    let order: Expr<$unsigned> = $order;
                    (order >> shift as $unsigned).cast::<u32>() & 15
                }
            }
        )*
    };
}

macro_rules! signed_keys {
    ($($type:ty, $unsigned:ty;)*) => {
        sort_keys!($($type, $unsigned, |bits| bits ^ (1 << (<$unsigned>::BITS - 1));)*);
    };
}

// The bits of floats have the order of numbers with a sign bit: those of
// negative ones grow the other way.
macro_rules! float_keys {
    ($($type:ty, $unsigned:ty;)*) => {
        sort_keys!($($type, $unsigned, |bits| {
            let sign: $unsigned = 1 << (<$unsigned>::BITS - 1);
            let negative = (bits & sign).compare(CompareOp::Ne, 0);
            negative.select::<$unsigned>(!bits, bits ^ sign)
        };)*);
    };
}

sort_keys! {
    u8, u8, |bits| bits;
    u16, u16, |bits| bits;
    u32, u32, |bits| bits;
    u64, u64, |bits| bits;
}

signed_keys! {
    i8, u8;
    i16, u16;
    i32, u32;
    i64, u64;
}

float_keys! {
    half::f16, u16;
    f32, u32;
    f64, u64;
}
