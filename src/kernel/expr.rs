use super::{
    BaseOf, Element, Float, Flow, Integer, IntoValue, KernelType, Math, Number, Place, Primitive, Staged, Variable,
};
use crate::ir::{BinaryOp, Builder, CompareOp, Constant, Op, Scalar, Statement, UnaryOp, ValueID};
use half::f16;
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub};

/// Traits that nobody else can implement: with what they promise, others could reach memory
/// that they should not, and Mibri could not add anything to them.
pub(super) mod seal {
    pub trait Primitive {}
    pub trait Merge {}
    pub trait Condition {}
}

/// A scalar computed by the kernel.
pub struct Expr<T> {
    id: ValueID,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Expr<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Expr").field(&self.id).finish()
    }
}

impl<T> Clone for Expr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Expr<T> {}

impl<T: Primitive> Expr<T> {
    /// The value `id` of the kernel being built, which must have the type `T`.
    pub fn new(id: ValueID) -> Self {
        Self { id, of: PhantomData }
    }

    /// The number of the value in the kernel that is being built.
    pub fn id(self) -> ValueID {
        self.id
    }

    /// The value, if it is already known while the kernel is built.
    pub fn known(self) -> Option<Constant> {
        Builder::with(|b| b.constant_of(self.id))
    }

    /// One operation of the representation on the value.
    pub fn unary(self, op: UnaryOp) -> Self {
        Self::new(Builder::with(|b| b.unary(op, self.id)))
    }

    /// One operation of the representation on two values.
    pub fn binary(self, op: BinaryOp, other: impl IntoValue<T>) -> Self {
        let other = other.into_value().id;
        Self::new(Builder::with(|b| b.binary(op, self.id, other)))
    }

    /// Compares two values. Every comparison with NaN is false, except for "not equal".
    pub fn compare(self, op: CompareOp, other: impl IntoValue<T>) -> Expr<bool> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.compare(op, self.id, other)))
    }
}

impl<T: Primitive> IntoValue<T> for Expr<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Primitive> Staged for Expr<T> {
    type Type = T;

    fn stage(self) -> Self {
        self
    }
}

impl Expr<bool> {
    /// `yes` where this is true, `no` elsewhere. Both are computed.
    pub fn select<T: KernelType>(self, yes: impl IntoValue<T>, no: impl IntoValue<T>) -> T::Value {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        T::to_leaves(&yes.into_value(), &mut a);
        T::to_leaves(&no.into_value(), &mut b);
        let leaves: Vec<_> =
            Builder::with(|builder| a.iter().zip(&b).map(|(a, b)| builder.select(self.id, *a, *b)).collect());
        // SAFETY: either all are the leaves of `yes` or all those of `no`.
        unsafe { T::from_leaves(&leaves) }
    }
}

impl<T: Number> Expr<T> {
    /// Integers wrap at the minimum.
    pub fn abs(self) -> Self {
        self.unary(UnaryOp::Abs)
    }

    /// A NaN loses against a number.
    pub fn min(self, other: impl IntoValue<T>) -> Self {
        self.binary(BinaryOp::Min, other)
    }

    /// A NaN loses against a number.
    pub fn max(self, other: impl IntoValue<T>) -> Self {
        self.binary(BinaryOp::Max, other)
    }

    /// `max(low)`, then `min(high)`: a NaN becomes `low`, unlike in Rust.
    pub fn clamp(self, low: impl IntoValue<T>, high: impl IntoValue<T>) -> Self {
        self.max(low).min(high)
    }

    /// Converts as Rust's `as`.
    pub fn cast<U: Number>(self) -> Expr<U> {
        Expr::new(Builder::with(|b| b.cast(self.id, U::SCALAR)))
    }

    /// The same bits as a type of the same size.
    pub fn bitcast<U: Number>(self) -> Expr<U> {
        const { assert!(size_of::<T>() == size_of::<U>()) };
        Expr::new(Builder::with(|b| b.bitcast(self.id, U::SCALAR)))
    }
}

impl<T: Integer> Expr<T> {
    /// The number of bits that are one.
    pub fn count_ones(self) -> Self {
        self.unary(UnaryOp::CountOnes)
    }

    /// The width of the type for zero.
    pub fn leading_zeros(self) -> Self {
        self.unary(UnaryOp::LeadingZeros)
    }

    /// The width of the type for zero.
    pub fn trailing_zeros(self) -> Self {
        self.unary(UnaryOp::TrailingZeros)
    }

    /// The bits in the opposite order.
    pub fn reverse_bits(self) -> Self {
        self.unary(UnaryOp::ReverseBits)
    }
}

impl Expr<u32> {
    /// `self - other`, or zero where that would be negative.
    pub fn saturating_sub(self, other: impl IntoValue<u32>) -> Self {
        let other = other.into_value();
        self.compare(CompareOp::Gt, other).select::<u32>(self - other, 0)
    }

    /// The quotient rounded up.
    pub fn div_ceil(self, other: impl IntoValue<u32>) -> Self {
        let other = other.into_value();
        let remainder = (self % other).compare(CompareOp::Ne, 0);
        self / other + remainder.select::<u32>(1, 0)
    }

    /// The high half of the 64-bit product.
    pub fn mul_high(self, other: impl IntoValue<u32>) -> Self {
        self.binary(BinaryOp::MulHigh, other)
    }

    /// The dot product of four signed bytes, packed lowest first.
    pub fn dot4_signed(self, other: impl IntoValue<u32>) -> Expr<i32> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.emit(Scalar::I32, Op::Dot4 { signed: true, a: self.id, b: other })))
    }

    /// The dot product of four unsigned bytes, packed lowest first.
    pub fn dot4_unsigned(self, other: impl IntoValue<u32>) -> Expr<u32> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.emit(Scalar::U32, Op::Dot4 { signed: false, a: self.id, b: other })))
    }
}

impl<T: Float> Expr<T> {
    /// The largest whole number that is not above it.
    pub fn floor(self) -> Self {
        self.unary(UnaryOp::Floor)
    }

    /// The smallest whole number that is not below it.
    pub fn ceil(self) -> Self {
        self.unary(UnaryOp::Ceil)
    }

    /// To the nearest integer, ties to even.
    pub fn round_ties_even(self) -> Self {
        self.unary(UnaryOp::Round)
    }

    /// The whole number next to it in the direction of zero.
    pub fn trunc(self) -> Self {
        self.unary(UnaryOp::Trunc)
    }

    /// `self - self.floor()`
    pub fn fract(self) -> Self {
        self - self.floor()
    }

    /// The square root. NaN for numbers below zero.
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }

    /// `self * a + b`, rounded once. Slow on a processor without the
    /// instruction; plain `*` and `+` are fused where it exists. Vulkan
    /// devices without `VK_KHR_shader_fma` may round twice.
    pub fn mul_add(self, a: impl IntoValue<T>, b: impl IntoValue<T>) -> Self {
        let (a, b) = (a.into_value().id, b.into_value().id);
        Self::new(Builder::with(|builder| builder.emit(T::SCALAR, Op::Fma(self.id, a, b))))
    }

    /// Whether it is NaN.
    pub fn is_nan(self) -> Expr<bool> {
        self.compare(CompareOp::Ne, self)
    }

    /// 1 or -1, by the sign bit; NaN stays NaN.
    pub fn signum(self) -> Self {
        let one = T::from_f64(1.0).constant();
        // The reciprocal tells the two zeros apart.
        let zero = T::from_f64(0.0);
        let negative = self.compare(CompareOp::Lt, zero) | (one / self).compare(CompareOp::Lt, zero);
        let sign = negative.select::<T>(-one, one);
        self.is_nan().select::<T>(self, sign)
    }
}

macro_rules! operators {
    ($($trait:ident $method:ident $op:ident $bound:ident;)*) => {
        $(
            impl<T: $bound> $trait<Expr<T>> for Expr<T> {
                type Output = Self;

                fn $method(self, other: Self) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }

            impl<T: $bound> $trait<T> for Expr<T> {
                type Output = Self;

                fn $method(self, other: T) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }
        )*
    };
}

/// Types with bitwise operators.
pub trait Bits: Primitive {}

operators! {
    Add add Add Number;
    Sub sub Sub Number;
    Mul mul Mul Number;
    Div div Div Number;
    BitAnd bitand And Bits;
    BitOr bitor Or Bits;
    BitXor bitxor Xor Bits;
    Shl shl Shl Integer;
    Shr shr Shr Integer;
}

impl<T: Number> Rem for Expr<T> {
    type Output = Self;

    fn rem(self, other: Self) -> Self {
        let own = T::SCALAR.is_float() && Builder::with(|b| b.target().own_math);
        if !own {
            self.binary(BinaryOp::Rem, other)
        } else if T::SCALAR == Scalar::F64 {
            Math::remainder_f64(self.cast::<f64>(), other.cast::<f64>()).cast::<T>()
        } else {
            Math::remainder(self.cast::<f32>(), other.cast::<f32>()).cast::<T>()
        }
    }
}

impl<T: Number> Rem<T> for Expr<T> {
    type Output = Self;

    fn rem(self, other: T) -> Self {
        self % other.constant()
    }
}

impl<T: Number> Neg for Expr<T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}

impl<T: Bits> Not for Expr<T> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnaryOp::Not)
    }
}

macro_rules! constant_first {
    ($type:ty: $($trait:ident $method:ident),*) => {
        $(
            impl $trait<Expr<$type>> for $type {
                type Output = Expr<$type>;

                fn $method(self, other: Expr<$type>) -> Expr<$type> {
                    $trait::$method(self.constant(), other)
                }
            }
        )*
    };
}

/// Two things `<`, `==` and the like compare: values of the kernel, constants
/// or one of each. Two constants are compared while the kernel is built.
pub trait Comparable<Other> {
    /// `bool` for two constants, or a value of the kernel.
    type Output: Condition;

    /// Compares both.
    fn compare_with(self, op: CompareOp, other: Other) -> Self::Output;
}

impl<T: Primitive> Comparable<Expr<T>> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: Expr<T>) -> Expr<bool> {
        self.compare(op, other)
    }
}

impl<T: Primitive> Comparable<T> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: T) -> Expr<bool> {
        self.compare(op, other)
    }
}

macro_rules! compare_constants {
    ($($type:ty),*) => {
        $(
            impl Comparable<$type> for $type {
                type Output = bool;

                fn compare_with(self, op: CompareOp, other: $type) -> bool {
                    match op {
                        CompareOp::Eq => self == other,
                        CompareOp::Ne => self != other,
                        CompareOp::Lt => self < other,
                        CompareOp::Le => self <= other,
                        CompareOp::Gt => self > other,
                        CompareOp::Ge => self >= other,
                    }
                }
            }
        )*
    };
}

compare_constants!(bool, i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f16, f32, f64, &str);

macro_rules! compare_constant_first {
    ($($type:ty),*) => {
        $(
            impl Comparable<Expr<$type>> for $type {
                type Output = Expr<bool>;

                fn compare_with(self, op: CompareOp, other: Expr<$type>) -> Expr<bool> {
                    self.constant().compare(op, other)
                }
            }
        )*
    };
}

compare_constant_first!(bool, i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);

/// Conversion with `as`.
pub trait Cast<To> {
    /// What the conversion gives.
    type Output;

    /// Converts as Rust does: floats to integers saturate, and NaN becomes zero.
    fn cast_to(self) -> Self::Output;
}

impl<From: Primitive, To: Number> Cast<To> for Expr<From> {
    type Output = Expr<To>;

    fn cast_to(self) -> Expr<To> {
        Expr::new(Builder::with(|b| b.cast(self.id, To::SCALAR)))
    }
}

macro_rules! cast_constants {
    ($($from:ty => $($to:ty),*;)*) => {
        $($(
            impl Cast<$to> for $from {
                type Output = $to;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $to {
                    self as $to
                }
            }
        )*)*
    };
}

macro_rules! all_numbers {
    ($($type:ident: $($op:ident),*;)*) => {
        $(
            constant_first!($type: Add add, Sub sub, Mul mul, Div div, Rem rem $(, $op)*);
        )*
    };
    () => {};
}

macro_rules! integers {
    ($($type:ident),*) => {
        $(
            impl Bits for $type {}
            constant_first!($type: Add add, Sub sub, Mul mul, Div div, Rem rem, BitAnd bitand, BitOr bitor,
                BitXor bitxor, Shl shl, Shr shr);
            cast_constants! { $type => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64; }
        )*
    };
}

integers!(i8, u8, i16, u16, i32, u32, i64, u64);
impl Bits for bool {}
cast_constants! {
    usize => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    isize => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    f32 => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    f64 => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    bool => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize;
}

/// The same from and to halves, which are no type of the language itself.
macro_rules! cast_halves {
    ($($type:ty),*) => {
        $(
            impl Cast<f16> for $type {
                type Output = f16;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> f16 {
                    Constant::nearest_half(self as f64)
                }
            }

            impl Cast<$type> for f16 {
                type Output = $type;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $type {
                    self.to_f64() as $type
                }
            }
        )*
    };
}

cast_halves!(i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64);

impl Cast<f16> for f16 {
    type Output = f16;

    fn cast_to(self) -> f16 {
        self
    }
}

all_numbers! {
    f16: ;
    f32: ;
    f64: ;
}

/// What `if` and `while` test. A `bool` known while the kernel is built
/// chooses what goes into the kernel, an `Expr<bool>` is tested by it.
/// Only Mibri implements it.
pub trait Condition: seal::Condition + Copy {
    /// The type of `self && other`.
    type And<B: Condition>: Condition;

    /// A condition that is known already.
    fn from_bool(value: bool) -> Self;
    /// Records the branch that is taken, or both if only the device knows.
    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R;
    /// `self && other`. What `other` does only happens if `self` is true.
    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> Self::And<B>;
    /// `self || other`. What `other` does only happens if `self` is false.
    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> Self::And<B>;
    /// The condition as a value of the kernel.
    fn into_expr(self) -> Expr<bool>;
}

impl seal::Condition for bool {}
impl seal::Condition for Expr<bool> {}

impl Condition for bool {
    type And<B: Condition> = B;

    fn from_bool(value: bool) -> Self {
        value
    }

    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R {
        if self { then() } else { otherwise() }
    }

    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> B {
        if self { other() } else { B::from_bool(false) }
    }

    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> B {
        if self { B::from_bool(true) } else { other() }
    }

    fn into_expr(self) -> Expr<bool> {
        self.constant()
    }
}

impl Expr<bool> {
    /// `&&` and `||`: `other` is computed only if it decides, unless it is
    /// free of effects.
    fn lazily(self, op: BinaryOp, other: impl FnOnce() -> Self) -> Self {
        Builder::with(Builder::open);
        let other = other();
        let block = Builder::with(Builder::close);
        if block.iter().all(|s| matches!(s, Statement::Let(_, op) if op.is_pure())) {
            return Builder::with(|b| {
                block.into_iter().for_each(|s| b.push(s));
                Self::new(b.binary(op, self.id, other.id))
            });
        }
        let result: Place<bool> = Flow::variable(self);
        Builder::with(Builder::open);
        Builder::with(|b| block.into_iter().for_each(|s| b.push(s)));
        result.set(other);
        Builder::with(|b| {
            let then = b.close();
            let condition = if op == BinaryOp::And { self.id } else { b.unary(UnaryOp::Not, self.id) };
            b.push(Statement::If { condition, then, otherwise: Vec::new() });
        });
        result.get()
    }
}

impl Condition for Expr<bool> {
    type And<B: Condition> = Self;

    fn from_bool(value: bool) -> Self {
        value.constant()
    }

    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R {
        if let Some(known) = self.known() {
            return if known.bits == 1 { then() } else { otherwise() };
        }
        let slot = R::reserve();
        Builder::with(Builder::open);
        then().store(&slot);
        let then = Builder::with(Builder::close);
        Builder::with(Builder::open);
        otherwise().store(&slot);
        Builder::with(|b| {
            let otherwise = b.close();
            b.push(Statement::If { condition: self.id, then, otherwise });
        });
        // SAFETY: both branches stored a value.
        unsafe { R::load(&slot) }
    }

    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> Self {
        self.lazily(BinaryOp::And, || other().into_expr())
    }

    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> Self {
        self.lazily(BinaryOp::Or, || other().into_expr())
    }

    fn into_expr(self) -> Self {
        self
    }
}

/// What the branches of an `if` can give: nothing, values or tuples of them. Only Mibri
/// implements it.
pub trait Merge: seal::Merge + Sized {
    /// Variables both branches write their result to.
    type Slot;

    /// Whether what the variables hold at first is a value that is safe to use,
    /// see [`KernelType::PLAIN`].
    const PLAIN: bool;

    /// Makes the variables.
    fn reserve() -> Self::Slot;
    /// Writes a result to the variables.
    fn store(self, slot: &Self::Slot);
    /// # Safety
    ///
    /// A value must have been stored whenever the kernel gets here.
    unsafe fn load(slot: &Self::Slot) -> Self;
}

impl seal::Merge for () {}
impl<V: Staged + IntoValue<<V as Staged>::Type>> seal::Merge for V where V::Type: KernelType<Value = V> {}

impl Merge for () {
    type Slot = ();

    const PLAIN: bool = true;

    fn reserve() {}
    fn store(self, (): &()) {}
    unsafe fn load((): &()) {}
}

impl<V: Staged + IntoValue<<V as Staged>::Type>> Merge for V
where
    V::Type: KernelType<Value = V>,
{
    // (Not a plain base: what is stored would go wherever that of another type
    // leads.)
    type Slot = BaseOf<V::Type>;

    const PLAIN: bool = <V::Type as KernelType>::PLAIN;

    fn reserve() -> Self::Slot {
        Flow::reserve::<V::Type>()
    }

    fn store(self, slot: &Self::Slot) {
        // SAFETY: all leaves of the type exist there.
        unsafe { <V::Type as KernelType>::place(slot.get()) }.set(self);
    }

    unsafe fn load(slot: &Self::Slot) -> V {
        // SAFETY: as above.
        unsafe { <V::Type as KernelType>::place(slot.get()) }.get()
    }
}

macro_rules! merge_tuples {
    ($($($name:ident $index:tt),*;)*) => {
        $(
            impl<$($name: Merge),*> seal::Merge for ($($name,)*) {}

            impl<$($name: Merge),*> Merge for ($($name,)*) {
                type Slot = ($($name::Slot,)*);

                const PLAIN: bool = true $(&& $name::PLAIN)*;

                fn reserve() -> Self::Slot {
                    ($($name::reserve(),)*)
                }

                fn store(self, slot: &Self::Slot) {
                    $(self.$index.store(&slot.$index);)*
                }

                unsafe fn load(slot: &Self::Slot) -> Self {
                    // SAFETY: passed on to the caller.
                    unsafe { ($($name::load(&slot.$index),)*) }
                }
            }
        )*
    };
}

merge_tuples! {
    A 0, B 1;
    A 0, B 1, C 2;
    A 0, B 1, C 2, D 3;
    A 0, B 1, C 2, D 3, E 4;
    A 0, B 1, C 2, D 3, E 4, F 5;
}

/// What the macros turn operators and literals into, where Rust's own
/// operators cannot be used: Rust's comparisons always give a `bool`.
#[derive(Debug)]
pub struct Language;

impl Language {
    /// `a == b`
    pub fn eq<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Eq, b)
    }

    /// `a != b`
    pub fn ne<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Ne, b)
    }

    /// `a < b`
    pub fn lt<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Lt, b)
    }

    /// `a <= b`
    pub fn le<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Le, b)
    }

    /// `a > b`
    pub fn gt<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Gt, b)
    }

    /// `a >= b`
    pub fn ge<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Ge, b)
    }

    /// `from as To`
    pub fn cast<To, From: Cast<To>>(from: From) -> From::Output {
        from.cast_to()
    }

    /// An integer literal whose type follows from its use.
    pub fn integer<T: Integer>(value: i128) -> Expr<T> {
        if Constant::integer(T::SCALAR, value).as_integer() != Some(value) {
            Builder::with(|b| b.error(format!("{value} is out of the range of {:?}", T::SCALAR)));
        }
        Expr::new(Builder::with(|b| b.constant(Constant::integer(T::SCALAR, value))))
    }

    /// A float literal whose type follows from its use.
    pub fn float<T: Float>(value: f64) -> Expr<T> {
        T::from_f64(value).constant()
    }

    /// The same for a literal that would be rounded twice on its way to `f32`:
    /// `single` is the nearest one.
    pub fn decimal<T: Float>(value: f64, single: f32) -> Expr<T> {
        Self::float(if T::SCALAR == Scalar::F32 { single.into() } else { value })
    }

    /// Computes `body` without fusing its products and sums, so that it gives
    /// the same result on every target.
    pub fn precise<R>(body: impl FnOnce() -> R) -> R {
        Builder::precisely(body)
    }

    /// Computes `body` without checking that its indices are inside of buffers
    /// and arrays.
    ///
    /// # Safety
    ///
    /// They must be.
    pub unsafe fn unchecked<R>(body: impl FnOnce() -> R) -> R {
        // SAFETY: passed on to the caller.
        unsafe { Builder::unchecked(body) }
    }

    /// Bytes of an element in a buffer.
    pub const fn size_of<T: Element>() -> u32 {
        size_of::<T>() as u32
    }
}
