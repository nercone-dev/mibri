//! Everything that the code of Mibri's macros names.
//!
//! This is no interface for anybody else, and may change in any version. What kernels
//! are written with is in [`mod@crate::kernel`].

pub use crate::buffer::Buffer;
pub use crate::invocation::Invocation;
pub use crate::ir::{Access, Stage, ValueID};
pub use crate::kernel::condition::{Condition, Merge};
pub use crate::kernel::language::{Cast, Comparable};
pub use crate::kernel::place::{BaseOf, PlaceBase};
pub use crate::kernel::shader::{FragmentOutput, VertexOutput};
pub use crate::kernel::types::{Leaf, Staged};
pub use crate::kernel::{Argument, Flow, IntoValue, KernelType, Language, Shader, Variable, View};
pub use bytemuck::{Pod, Zeroable};

use crate::ir::{Builder, Constant, Scalar, Statement};
use crate::kernel::{Expr, Float, Integer};
use std::cell::Cell;

/// What macros turn literals, functions and `return` into.
#[derive(Debug)]
pub struct Support;

impl Support {
    /// An integer literal whose type follows from its use.
    pub fn integer<T: Integer>(value: i128) -> Expr<T> {
        let constant = Constant::integer(T::SCALAR, value);
        if constant.as_integer() != Some(value) {
            Builder::with(|b| b.error(format!("{value} is out of the range of {:?}", T::SCALAR)));
        }
        Expr::new(Builder::with(|b| b.constant(constant)))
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

    /// A variable that is assigned before it is read. (Rust sees to that, and the
    /// macros do not: read before, it is zero, and never what an earlier round of
    /// a loop left.)
    pub fn uninitialized<T: KernelType>() -> T::Place {
        const { assert!(T::PLAIN, "a variable for a texture or sampler needs a value") };
        // SAFETY: the type is plain.
        Flow::variable(unsafe { Flow::zero::<T>() })
    }

    /// An `if` with a result, one branch of which leaves the function or loop
    /// instead of giving one. `leaves` says which: the one for this value of
    /// the condition.
    pub fn if_else_leaving<R: Merge>(
        condition: impl Condition,
        leaves: bool,
        leave: impl FnOnce(),
        value: impl FnOnce() -> R,
    ) -> R {
        const { assert!(R::PLAIN, "a texture or sampler cannot come out of an `if` with a branch that leaves") };
        let slot = R::reserve();
        let value = || value().store(&slot);
        if leaves {
            condition.choose(leave, value)
        } else {
            condition.choose(value, leave)
        }
        // SAFETY: the type is plain, and where the kernel does not leave, the
        // value was stored.
        unsafe { R::load(&slot) }
    }

    /// Notes that a function of the kernel language is entered, until what it
    /// gives is dropped.
    ///
    /// # Panics
    ///
    /// If more than 256 are entered inside of each other. A recursion that ends
    /// only where the device says so would never end while the kernel is built.
    #[track_caller]
    pub fn enter() -> impl Drop {
        const MOST: u32 = 256;
        thread_local! {
            static DEPTH: Cell<u32> = const { Cell::new(0) };
        }
        struct Entered;
        impl Drop for Entered {
            fn drop(&mut self) {
                DEPTH.set(DEPTH.get() - 1);
            }
        }
        DEPTH.set(DEPTH.get() + 1);
        let entered = Entered;
        assert!(
            DEPTH.get() <= MOST,
            "functions of a kernel call each other more than {MOST} deep: only constants can end a recursion"
        );
        entered
    }

    /// The body of a function with `return` in it: `body` gets the variable
    /// that `return` writes the result to.
    pub fn function<T: KernelType>(body: impl FnOnce(T::Place) -> T::Value) -> T::Value {
        let result = Self::uninitialized::<T>();
        Self::procedure(|| {
            let last = body(result);
            result.set(last);
        });
        result.get()
    }

    /// The body of a function without a result but with `return` in it.
    pub fn procedure(body: impl FnOnce()) {
        let ((), block) = Flow::block(body);
        Builder::with(|b| {
            let block = b.contain_exits(block);
            block.into_iter().for_each(|statement: Statement| b.push(statement));
        });
    }
}
