//! Shaders that run inside of a compute kernel, as the rasterizer made of kernels has them
//! (`render/raster`). They find there what the hardware tells other shaders.

use crate::ir::{Builder, Builtin, LocalID};
use std::cell::Cell;
use std::thread::LocalKey;

thread_local! {
    // Both have the number of the kernel ([`Builder::serial`]), as its body may build another one.
    static VERTEX: Cell<Option<(u64, [LocalID; 2])>> = const { Cell::new(None) };
    static FRAGMENT: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Where a vertex shader that runs inside a compute kernel finds its vertex.
pub(crate) struct VertexContext;

impl VertexContext {
    /// Runs `body` with the vertex and instance in these variables.
    pub fn with(vertex: LocalID, instance: LocalID, body: impl FnOnce()) {
        let _reset = Reset::replace(&VERTEX, (Builder::with(|b| b.serial()), [vertex, instance]));
        body();
    }

    /// The variable that stands for `builtin`, inside of [`with`](Self::with).
    pub(super) fn local(builtin: Builtin) -> Option<LocalID> {
        let (kernel, [vertex, instance]) = VERTEX.get()?;
        let is_here = kernel == Builder::with(|b| b.serial());
        is_here.then_some(if builtin == Builtin::VertexIndex { vertex } else { instance })
    }
}

/// Says that a fragment shader runs inside a compute kernel, whose lanes are
/// the pixels of squares of four.
pub(crate) struct FragmentContext;

impl FragmentContext {
    /// Runs `body`, which may do what only fragment shaders can.
    pub fn with(body: impl FnOnce()) {
        let _reset = Reset::replace(&FRAGMENT, Builder::with(|b| b.serial()));
        body();
    }

    /// Whether the kernel with this number is the one around the shader.
    pub fn is_active(serial: u64) -> bool {
        FRAGMENT.get() == Some(serial)
    }
}

/// Puts back what was there before, also when a kernel panics.
struct Reset<T: 'static>(&'static LocalKey<Cell<Option<T>>>, Option<T>);

impl<T> Reset<T> {
    fn replace(context: &'static LocalKey<Cell<Option<T>>>, value: T) -> Self {
        Self(context, context.replace(Some(value)))
    }
}

impl<T> Drop for Reset<T> {
    fn drop(&mut self) {
        self.0.set(self.1.take());
    }
}
