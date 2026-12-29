//! The builder of the current thread, and settings that hold for a part of a kernel.

use super::Builder;
use super::arguments::ArgumentTable;
use crate::ir::*;
use std::cell::RefCell;

thread_local! {
    static CURRENT: RefCell<Option<Builder>> = const { RefCell::new(None) };
}

/// Puts back the builder that was active before, also when a kernel panics.
struct Restore(Option<Builder>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        CURRENT.with(|current| *current.borrow_mut() = previous);
    }
}

/// A setting of the current builder that has another value until this is dropped, also when a
/// kernel panics and its caller goes on: what follows must not lose its checks.
struct Setting<T> {
    field: fn(&mut Builder) -> &mut T,
    before: Option<T>,
}

impl<T> Setting<T> {
    fn change(field: fn(&mut Builder) -> &mut T, value: T) -> Self {
        let before = Builder::with(|b| std::mem::replace(field(b), value));
        Self { field, before: Some(before) }
    }
}

impl<T> Drop for Setting<T> {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            if let Ok(mut current) = current.try_borrow_mut()
                && let (Some(builder), Some(before)) = (current.as_mut(), self.before.take())
            {
                *(self.field)(builder) = before;
            }
        });
    }
}

impl Builder {
    /// Runs `body` with this as the builder of the thread, and gives it back.
    pub(super) fn run(self, body: impl FnOnce()) -> Option<Self> {
        let _restore = Restore(CURRENT.with(|current| current.borrow_mut().replace(self)));
        body();
        CURRENT.with(|current| current.borrow_mut().take())
    }

    /// Gives `f` the builder of the kernel being built on this thread, to add
    /// statements the kernel language does not have.
    ///
    /// # Safety
    ///
    /// The builder checks that a kernel is well-formed, but takes addresses,
    /// bounds and limits as they are given: accesses must stay inside of the
    /// buffers and arrays of the kernel.
    ///
    /// # Panics
    ///
    /// Outside of a kernel: the kernel language has no meaning there.
    #[track_caller]
    pub unsafe fn access<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        Self::with(f)
    }

    /// [`access`](Self::access) for the kernel language itself.
    #[track_caller]
    pub(crate) fn with<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        CURRENT.with(|current| {
            f(current.borrow_mut().as_mut().expect("the kernel language can only be used inside a kernel"))
        })
    }

    /// Runs `describe`, whose accesses are not checked.
    ///
    /// # Safety
    ///
    /// They must stay inside of the buffers and arrays.
    pub(crate) unsafe fn unchecked<R>(describe: impl FnOnce() -> R) -> R {
        let _setting = Setting::change(|b| &mut b.checked, false);
        describe()
    }

    /// Runs `describe`, where `a * b + c` is rounded twice.
    pub(crate) fn precisely<R>(describe: impl FnOnce() -> R) -> R {
        let _setting = Setting::change(|b| &mut b.precise, true);
        describe()
    }

    /// Runs `describe`, where the variables that are assigned to may add up floats in any order.
    pub(crate) fn in_any_order<R>(describe: impl FnOnce() -> R) -> R {
        let _setting = Setting::change(|b| &mut b.any_order, true);
        describe()
    }

    /// Runs `describe` with parameters that are read from the argument block at
    /// this address instead of the kernel's own.
    ///
    /// # Safety
    ///
    /// There has to be a block for the parameters in `expected`, with the header,
    /// and what it names has to be alive when the kernel runs. Whether `describe`
    /// takes just these is checked.
    pub(crate) unsafe fn with_arguments_at<R>(
        address: ValueID,
        expected: &[Parameter],
        describe: impl FnOnce() -> R,
    ) -> R {
        let table = ArgumentTable { address, end: Kernel::HEADER, parameters: Vec::new() };
        let _setting = Setting::change(|b| &mut b.table, Some(table));
        let result = describe();
        Self::with(|b| {
            if b.table.as_ref().is_none_or(|table| table.parameters != expected) {
                b.error("a shader takes other parameters than it was given arguments");
            }
        });
        result
    }

    /// Runs `describe` as if this were the size of the dispatch.
    pub(crate) fn with_size<R>(size: [ValueID; 3], describe: impl FnOnce() -> R) -> R {
        let _setting = Setting::change(|b| &mut b.size, Some(size));
        describe()
    }
}
