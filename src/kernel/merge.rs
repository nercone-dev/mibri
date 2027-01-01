use crate::ir::Value;

/// A value of a kernel, as the scalars it is made of.
///
/// Where two ways through a kernel meet, each scalar becomes the one of the way
/// that was taken. This is how variables get through `if` and loops.
pub trait Merge {
    /// Calls `visit` with each scalar, always in the same order.
    fn each(&mut self, visit: &mut dyn FnMut(&mut Value));

    /// Calls `visit` with the number of each array and buffer that the value stands
    /// for. They are no values: which one a variable names cannot depend on a
    /// value of the kernel.
    fn places(&self, _visit: &mut dyn FnMut(u32)) {}

    /// A value for code that can never run.
    fn dead() -> Self
    where
        Self: Sized;
}

/// A value that has a counterpart in kernels: a value of the host becomes a
/// constant, and a value of a kernel stays what it is.
pub trait Lift {
    type Kernel: Merge;

    fn lift(self) -> Self::Kernel;
}

impl Merge for () {
    fn each(&mut self, _: &mut dyn FnMut(&mut Value)) {}

    fn dead() -> Self {}
}

impl Lift for () {
    type Kernel = ();

    fn lift(self) {}
}

macro_rules! tuple {
    ($($name:ident $index:tt),+) => {
        impl<$($name: Merge),+> Merge for ($($name,)+) {
            fn each(&mut self, visit: &mut dyn FnMut(&mut Value)) {
                $(self.$index.each(visit);)+
            }

            fn places(&self, visit: &mut dyn FnMut(u32)) {
                $(self.$index.places(visit);)+
            }

            fn dead() -> Self {
                ($($name::dead(),)+)
            }
        }

        impl<$($name: Lift),+> Lift for ($($name,)+) {
            type Kernel = ($($name::Kernel,)+);

            fn lift(self) -> Self::Kernel {
                ($(self.$index.lift(),)+)
            }
        }
    };
}

tuple!(A 0);
tuple!(A 0, B 1);
tuple!(A 0, B 1, C 2);
tuple!(A 0, B 1, C 2, D 3);
tuple!(A 0, B 1, C 2, D 3, E 4);
tuple!(A 0, B 1, C 2, D 3, E 4, F 5);
