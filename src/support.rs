//! What the code that the macros write calls.
//!
//! This is no interface for programs: it changes with the macros, which is why
//! `mibri-macros` has to be of the same version as `mibri`.

use crate::ir::{self, Branch, Builder, Repeat, Statement, UnaryOp, Value};
use crate::kernel::{
    Array, Expr, Integer, KernelType, Layout, Lift, Merge, Number, Primitive, Vector2, Vector3, Vector4, View, ViewMut,
};
use std::ops::Index;

pub use crate::device::{Constant, Invocation, Key, Resource};

/// The functions that syntax of kernels is turned into.
#[derive(Debug)]
pub struct Support;

impl Support {
    /// A value as one of a kernel: what `let mut` holds.
    pub fn lift<T: Lift>(value: T) -> T::Kernel {
        value.lift()
    }

    /// The value of a block that was left before its end.
    pub fn never<K: Merge>() -> K {
        K::dead()
    }

    /// `return` in a kernel.
    pub fn leave() {
        Builder::with(|builder| builder.exit(Statement::Return));
    }

    /// A parameter that is a value.
    pub fn value<T: KernelType>() -> T::Value {
        let scalars = Layout::of::<T>().into_iter().map(|(_, scalar)| {
            Builder::with(|builder| {
                let parameter = builder.parameter(ir::Parameter::Value(scalar));
                builder.compute(ir::Operation::Parameter(parameter))
            })
        });
        Layout::value::<T>(scalars.collect::<Vec<_>>())
    }

    /// A parameter `&[T]`.
    pub fn view<T: KernelType>() -> View<T> {
        View::parameter()
    }

    /// A parameter `&mut [T]`.
    pub fn view_mut<T: KernelType>() -> ViewMut<T> {
        ViewMut::parameter()
    }

    /// A parameter `&R`.
    pub fn shared<R: Resource>() -> R::Read {
        R::read()
    }

    /// A parameter `&mut R`.
    pub fn exclusive<R: Resource>() -> R::Write {
        R::write()
    }

    fn scalars(variables: &mut [&mut dyn Merge]) -> Vec<Value> {
        let mut scalars = Vec::new();
        for variable in variables {
            variable.each(&mut |scalar| scalars.push(*scalar));
        }
        scalars
    }

    /// The arrays and buffers that variables stand for.
    fn places(variables: &[&mut dyn Merge]) -> Vec<u32> {
        let mut places = Vec::new();
        variables.iter().for_each(|variable| variable.places(&mut |place| places.push(place)));
        places
    }

    /// # Panics
    ///
    /// If variables stand for other arrays or buffers than before.
    fn stay(places: &[u32], variables: &[&mut dyn Merge]) {
        assert!(
            places == Self::places(variables),
            "which array or buffer a variable is cannot depend on a value of the kernel"
        );
    }

    fn assign(variables: &mut [&mut dyn Merge], scalars: &[Value]) {
        let mut scalars = scalars.iter();
        for variable in variables {
            variable.each(&mut |scalar| *scalar = *scalars.next().expect("variables keep their scalars"));
        }
    }

    /// Starts an `if`. `variables` are those that its blocks may change.
    pub fn branch(condition: impl Condition, variables: &mut [&mut dyn Merge]) -> If {
        If(match condition.decide() {
            Decision::Fixed(condition) => Choice::Fixed(condition),
            Decision::Value(condition) => Choice::Recorded {
                branch: Builder::with(|builder| Branch::new(builder, condition)),
                saved: Self::scalars(variables),
                places: Self::places(variables),
            },
        })
    }

    /// Starts a `loop` or `while`. `variables` are those that its body may change.
    pub fn repeat(variables: &mut [&mut dyn Merge]) -> Loop {
        let mut scalars = Self::scalars(variables);
        let repeat = Builder::with(|builder| Repeat::new(builder, &mut scalars));
        Self::assign(variables, &scalars);
        Loop(repeat, Self::places(variables))
    }

    /// Starts a `for` over a range, and gives its counter.
    pub fn count<T: Integer>(
        start: impl Into<Expr<T>>,
        end: impl Into<Expr<T>>,
        variables: &mut [&mut dyn Merge],
    ) -> (Loop, Expr<T>) {
        let (start, end) = (start.into().value(), end.into().value());
        let mut scalars = Self::scalars(variables);
        let repeat = Builder::with(|builder| Repeat::counted(builder, start, end, &mut scalars));
        Self::assign(variables, &scalars);
        let counter = Expr::from_value(repeat.counter());
        (Loop(repeat, Self::places(variables)), counter)
    }

    /// Before a `break` or `continue` of a loop that runs while the kernel is
    /// recorded, inside of these `if`s.
    ///
    /// # Panics
    ///
    /// If a value of the kernel decides one of the `if`s: both of its blocks are
    /// recorded, so the loop would be left in any case.
    pub fn fixed(conditions: &[&If]) {
        let fixed = conditions.iter().all(|condition| matches!(condition.0, Choice::Fixed(_)));
        assert!(fixed, "a loop that is unrolled cannot be left where a value of the kernel decides: use a `while`");
    }

    pub fn eq<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.equal(b)
    }

    pub fn ne<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.unequal(b)
    }

    pub fn lt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.less(b)
    }

    pub fn le<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.less_equal(b)
    }

    pub fn gt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.greater(b)
    }

    pub fn ge<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
        a.greater_equal(b)
    }

    /// `a && b`: `b` is only computed where `a` holds.
    pub fn and<A: Both<B>, B>(a: A, b: impl FnOnce() -> B) -> A::Output {
        a.both(b)
    }

    /// `a || b`: `b` is only computed where `a` does not hold.
    pub fn or<A: Both<B>, B>(a: A, b: impl FnOnce() -> B) -> A::Output {
        a.either(b)
    }

    /// `value as To`.
    pub fn cast<To, T: Cast<To>>(value: T) -> T::Output {
        value.cast()
    }
}

/// What an `if` or `while` is decided by.
pub trait Condition {
    fn decide(self) -> Decision;
}

/// Whether a condition is known while the kernel is recorded.
#[derive(Debug)]
pub enum Decision {
    /// The kernel only gets the block that is taken.
    Fixed(bool),
    Value(Value),
}

impl Condition for bool {
    fn decide(self) -> Decision {
        Decision::Fixed(self)
    }
}

impl Condition for Expr<bool> {
    fn decide(self) -> Decision {
        match Builder::with(|builder| builder.constant_of(self.value())) {
            Some(bits) => Decision::Fixed(bits != 0),
            None => Decision::Value(self.value()),
        }
    }
}

enum Choice {
    Fixed(bool),
    Recorded { branch: Branch, saved: Vec<Value>, places: Vec<u32> },
}

/// An `if` whose blocks are recorded one after the other.
pub struct If(Choice);

impl If {
    /// Whether to go through the first block.
    pub fn then(&self) -> bool {
        !matches!(self.0, Choice::Fixed(false))
    }

    /// Whether to go through the second block.
    pub fn other(&self) -> bool {
        !matches!(self.0, Choice::Fixed(true))
    }

    /// Ends the first block, which gave `then` unless it was left, and starts the
    /// second.
    pub fn otherwise<A: Lift>(&mut self, variables: &mut [&mut dyn Merge], then: Option<A>) -> Then<A> {
        let mut then = then.map(Lift::lift);
        if let Choice::Recorded { branch, saved, places } = &mut self.0 {
            Support::stay(places, variables);
            let mut scalars = Support::scalars(variables);
            if let Some(then) = &mut then {
                then.each(&mut |scalar| scalars.push(*scalar));
            }
            Builder::with(|builder| branch.otherwise(builder, scalars));
            Support::assign(variables, saved);
        }
        Then(then)
    }

    /// Ends the second block, and gives the value of the `if`: `values` are what
    /// the blocks gave, where they were not left.
    fn merge<K: Merge>(self, variables: &mut [&mut dyn Merge], values: [Option<K>; 2]) -> K {
        let [then, other] = values;
        let Choice::Recorded { branch, places, .. } = self.0 else {
            return then.or(other).unwrap_or_else(K::dead);
        };
        Support::stay(&places, variables);
        let mut scalars = Support::scalars(variables);
        let count = scalars.len();
        let mut result = match (then, other) {
            (then, Some(mut other)) => {
                if let Some(then) = &then {
                    let mut places = Vec::new();
                    then.places(&mut |place| places.push(place));
                    Support::stay(&places, &[&mut other]);
                }
                other.each(&mut |scalar| scalars.push(*scalar));
                then.unwrap_or(other)
            }
            (then, None) => then.unwrap_or_else(K::dead),
        };
        let merged = Builder::with(|builder| branch.finish(builder, scalars));
        Support::assign(variables, &merged[..count]);
        if merged.len() > count {
            Support::assign(&mut [&mut result], &merged[count..]);
        }
        result
    }

    /// The end of an `if` whose blocks both give a value.
    pub fn finish<A: Join<B>, B>(self, variables: &mut [&mut dyn Merge], then: Then<A>, other: Option<B>) -> A::Kernel {
        self.merge(variables, [then.0, other.map(A::join)])
    }

    /// The end of an `if` whose second block is left before its end.
    pub fn finish_then<A: Lift>(self, variables: &mut [&mut dyn Merge], then: Then<A>) -> A::Kernel {
        self.merge(variables, [then.0, None])
    }

    /// The end of an `if` whose first block is left before its end.
    pub fn finish_other<B: Lift>(self, variables: &mut [&mut dyn Merge], other: Option<B>) -> B::Kernel {
        self.merge(variables, [None, other.map(Lift::lift)])
    }
}

/// What the first block of an `if` gave.
pub struct Then<A: Lift>(Option<A::Kernel>);

/// Two values that the blocks of an `if` give: both become the same value of a
/// kernel. (The second type is a parameter, so that a literal in one block gets
/// its type from the other one.)
pub trait Join<Other>: Lift {
    fn join(other: Other) -> Self::Kernel;
}

impl Join<()> for () {
    fn join(_: ()) {}
}

impl<T: Primitive> Join<Expr<T>> for Expr<T> {
    fn join(other: Self) -> Self {
        other
    }
}

macro_rules! join {
    ($($type:ident)*) => {$(
        impl Join<$type> for Expr<$type> {
            fn join(other: $type) -> Self {
                Expr::new(other)
            }
        }

        impl Join<Expr<$type>> for $type {
            fn join(other: Expr<$type>) -> Expr<$type> {
                other
            }
        }

        impl Join<$type> for $type {
            fn join(other: $type) -> Expr<$type> {
                Expr::new(other)
            }
        }
    )*};
}

join!(bool u8 u16 u32 u64 i8 i16 i32 i64 f32 f64);

macro_rules! join_vector {
    ($($vector:ident)*) => {$(
        impl<T: Number> Join<$vector<Expr<T>>> for $vector<Expr<T>> {
            fn join(other: Self) -> Self {
                other
            }
        }

        impl<T: Number> Join<$vector<T>> for $vector<Expr<T>> {
            fn join(other: $vector<T>) -> Self {
                other.lift()
            }
        }

        impl<T: Number> Join<$vector<Expr<T>>> for $vector<T> {
            fn join(other: $vector<Expr<T>>) -> $vector<Expr<T>> {
                other
            }
        }

        impl<T: Number> Join<$vector<T>> for $vector<T> {
            fn join(other: Self) -> $vector<Expr<T>> {
                other.lift()
            }
        }
    )*};
}

join_vector!(Vector2 Vector3 Vector4);

macro_rules! join_tuple {
    ($($first:ident $second:ident $index:tt),+) => {
        impl<$($first: Join<$second>, $second),+> Join<($($second,)+)> for ($($first,)+) {
            fn join(other: ($($second,)+)) -> Self::Kernel {
                ($($first::join(other.$index),)+)
            }
        }
    };
}

join_tuple!(A A2 0);
join_tuple!(A A2 0, B B2 1);
join_tuple!(A A2 0, B B2 1, C C2 2);
join_tuple!(A A2 0, B B2 1, C C2 2, D D2 3);

impl<T: KernelType, const N: usize> Join<Array<T, N>> for Array<T, N> {
    fn join(other: Self) -> Self {
        other
    }
}

/// A loop whose body is being recorded.
pub struct Loop(Repeat, Vec<u32>);

impl Loop {
    /// The condition of a `while`: the loop is left where it does not hold.
    pub fn test(&self, condition: impl Condition, variables: &mut [&mut dyn Merge]) {
        let scalars = Support::scalars(variables);
        match condition.decide() {
            Decision::Fixed(true) => {}
            Decision::Fixed(false) => Builder::with(|builder| self.0.leave(builder, &scalars, Statement::Break)),
            Decision::Value(condition) => Builder::with(|builder| {
                let done = builder.unary(UnaryOp::Not, condition);
                builder.open();
                self.0.leave(builder, &scalars, Statement::Break);
                let (leave, _) = builder.close();
                builder.push(Statement::If(done, leave, Vec::new()));
            }),
        }
    }

    /// `break`.
    pub fn exit(&self, variables: &mut [&mut dyn Merge]) {
        Support::stay(&self.1, variables);
        let scalars = Support::scalars(variables);
        Builder::with(|builder| self.0.leave(builder, &scalars, Statement::Break));
    }

    /// `continue`.
    pub fn next(&self, variables: &mut [&mut dyn Merge]) {
        Support::stay(&self.1, variables);
        let scalars = Support::scalars(variables);
        Builder::with(|builder| self.0.leave(builder, &scalars, Statement::Continue));
    }

    /// The end of the body.
    pub fn end(self, variables: &mut [&mut dyn Merge]) {
        Support::stay(&self.1, variables);
        let mut scalars = Support::scalars(variables);
        Builder::with(|builder| self.0.finish(builder, &mut scalars));
        Support::assign(variables, &scalars);
    }
}

/// `==` and `!=`, which give a `bool` for values of the host and an `Expr<bool>`
/// for values of a kernel.
pub trait Equal<Other: ?Sized = Self> {
    type Output;

    fn equal(&self, other: &Other) -> Self::Output;
    fn unequal(&self, other: &Other) -> Self::Output;
}

impl<A: PartialEq<B> + ?Sized, B: ?Sized> Equal<B> for A {
    type Output = bool;

    fn equal(&self, other: &B) -> bool {
        self == other
    }

    fn unequal(&self, other: &B) -> bool {
        self != other
    }
}

impl<T: Primitive> Equal for Expr<T> {
    type Output = Expr<bool>;

    fn equal(&self, other: &Self) -> Expr<bool> {
        self.eq(*other)
    }

    fn unequal(&self, other: &Self) -> Expr<bool> {
        self.ne(*other)
    }
}

/// `<`, `<=`, `>` and `>=`, as [`Equal`].
pub trait Order<Other: ?Sized = Self> {
    type Output;

    fn less(&self, other: &Other) -> Self::Output;
    fn less_equal(&self, other: &Other) -> Self::Output;
    fn greater(&self, other: &Other) -> Self::Output;
    fn greater_equal(&self, other: &Other) -> Self::Output;
}

impl<A: PartialOrd<B> + ?Sized, B: ?Sized> Order<B> for A {
    type Output = bool;

    fn less(&self, other: &B) -> bool {
        self < other
    }

    fn less_equal(&self, other: &B) -> bool {
        self <= other
    }

    fn greater(&self, other: &B) -> bool {
        self > other
    }

    fn greater_equal(&self, other: &B) -> bool {
        self >= other
    }
}

impl<T: Number> Order for Expr<T> {
    type Output = Expr<bool>;

    fn less(&self, other: &Self) -> Expr<bool> {
        self.lt(*other)
    }

    fn less_equal(&self, other: &Self) -> Expr<bool> {
        self.le(*other)
    }

    fn greater(&self, other: &Self) -> Expr<bool> {
        self.gt(*other)
    }

    fn greater_equal(&self, other: &Self) -> Expr<bool> {
        self.ge(*other)
    }
}

/// Comparisons of a value of a kernel with one of the host. (One for each type: a
/// rule for all of them would stand in the way of those for values of the host.)
macro_rules! host_left {
    ($($type:ident)*) => {$(
        impl Equal<Expr<$type>> for $type {
            type Output = Expr<bool>;

            fn equal(&self, other: &Expr<$type>) -> Expr<bool> {
                other.eq(*self)
            }

            fn unequal(&self, other: &Expr<$type>) -> Expr<bool> {
                other.ne(*self)
            }
        }

        impl Equal<$type> for Expr<$type> {
            type Output = Expr<bool>;

            fn equal(&self, other: &$type) -> Expr<bool> {
                self.eq(*other)
            }

            fn unequal(&self, other: &$type) -> Expr<bool> {
                self.ne(*other)
            }
        }
    )*};
    (@order $($type:ident)*) => {$(
        impl Order<Expr<$type>> for $type {
            type Output = Expr<bool>;

            fn less(&self, other: &Expr<$type>) -> Expr<bool> {
                other.gt(*self)
            }

            fn less_equal(&self, other: &Expr<$type>) -> Expr<bool> {
                other.ge(*self)
            }

            fn greater(&self, other: &Expr<$type>) -> Expr<bool> {
                other.lt(*self)
            }

            fn greater_equal(&self, other: &Expr<$type>) -> Expr<bool> {
                other.le(*self)
            }
        }

        impl Order<$type> for Expr<$type> {
            type Output = Expr<bool>;

            fn less(&self, other: &$type) -> Expr<bool> {
                self.lt(*other)
            }

            fn less_equal(&self, other: &$type) -> Expr<bool> {
                self.le(*other)
            }

            fn greater(&self, other: &$type) -> Expr<bool> {
                self.gt(*other)
            }

            fn greater_equal(&self, other: &$type) -> Expr<bool> {
                self.ge(*other)
            }
        }
    )*};
}

host_left!(bool u8 u16 u32 u64 i8 i16 i32 i64 f32 f64);
host_left!(@order u8 u16 u32 u64 i8 i16 i32 i64 f32 f64);

/// `&&` and `||`, which compute their right side only where it decides.
pub trait Both<Other> {
    type Output;

    fn both(self, other: impl FnOnce() -> Other) -> Self::Output;
    fn either(self, other: impl FnOnce() -> Other) -> Self::Output;
}

impl Both<bool> for bool {
    type Output = bool;

    fn both(self, other: impl FnOnce() -> bool) -> bool {
        self && other()
    }

    fn either(self, other: impl FnOnce() -> bool) -> bool {
        self || other()
    }
}

impl Both<Expr<bool>> for bool {
    type Output = Expr<bool>;

    fn both(self, other: impl FnOnce() -> Expr<bool>) -> Expr<bool> {
        if self { other() } else { Expr::new(false) }
    }

    fn either(self, other: impl FnOnce() -> Expr<bool>) -> Expr<bool> {
        if self { Expr::new(true) } else { other() }
    }
}

impl<Other: Lift<Kernel = Expr<bool>>> Both<Other> for Expr<bool> {
    type Output = Expr<bool>;

    fn both(self, other: impl FnOnce() -> Other) -> Expr<bool> {
        let mut branch = Support::branch(self, &mut []);
        let then = branch.then().then(|| other().lift());
        let then = branch.otherwise(&mut [], then);
        let other = branch.other().then(|| Expr::new(false));
        branch.finish::<Expr<bool>, Expr<bool>>(&mut [], then, other)
    }

    fn either(self, other: impl FnOnce() -> Other) -> Expr<bool> {
        let mut branch = Support::branch(self, &mut []);
        let then = branch.then().then(|| Expr::new(true));
        let then = branch.otherwise(&mut [], then);
        let other = branch.other().then(|| other().lift());
        branch.finish::<Expr<bool>, Expr<bool>>(&mut [], then, other)
    }
}

/// `as`.
pub trait Cast<To> {
    type Output;

    fn cast(self) -> Self::Output;
}

impl<T: Primitive, To: Number> Cast<To> for Expr<T> {
    type Output = Expr<To>;

    fn cast(self) -> Expr<To> {
        Expr::cast(self)
    }
}

macro_rules! host_cast {
    ($($from:ident)*) => {
        $(host_cast!(@to $from: u8 u16 u32 u64 usize i8 i16 i32 i64 isize f32 f64);)*
    };
    (@to $from:ident: $($to:ident)*) => {$(
        impl Cast<$to> for $from {
            type Output = $to;

            fn cast(self) -> $to {
                self as $to
            }
        }
    )*};
}

host_cast!(u8 u16 u32 u64 usize i8 i16 i32 i64 isize f32 f64);
host_cast!(@to bool: u8 u16 u32 u64 usize i8 i16 i32 i64 isize);
host_cast!(@to char: u8 u16 u32 u64 usize i8 i16 i32 i64 isize);

/// `container[index]`, as a value.
pub trait Element<I> {
    type Output;

    fn element(&self, index: I) -> Self::Output;
}

/// `container[index] = value`.
pub trait SetElement<I, V> {
    fn set_element(&self, index: I, value: V);
}

impl<C: Index<I> + ?Sized, I> Element<I> for C
where
    C::Output: Clone,
{
    type Output = C::Output;

    fn element(&self, index: I) -> C::Output {
        self[index].clone()
    }
}

/// (One for each type of index: a rule for all of them would stand in the way of
/// the one for containers of the host.)
macro_rules! element {
    ($($index:ty)*) => {$(
        impl<T: KernelType> Element<$index> for View<T> {
            type Output = T::Value;

            fn element(&self, index: $index) -> T::Value {
                self.get(index)
            }
        }

        impl<T: KernelType> Element<$index> for ViewMut<T> {
            type Output = T::Value;

            fn element(&self, index: $index) -> T::Value {
                self.get(index)
            }
        }

        impl<T: KernelType, const N: usize> Element<$index> for Array<T, N> {
            type Output = T::Value;

            fn element(&self, index: $index) -> T::Value {
                self.get(index)
            }
        }
    )*};
}

element!(Expr<u32> u32);

impl<T: KernelType, I: Into<Expr<u32>>, V: Into<T::Value>> SetElement<I, V> for ViewMut<T> {
    fn set_element(&self, index: I, value: V) {
        self.set(index, value);
    }
}

impl<T: KernelType, I: Into<Expr<u32>>, V: Into<T::Value>, const N: usize> SetElement<I, V> for Array<T, N> {
    fn set_element(&self, index: I, value: V) {
        self.set(index, value);
    }
}
