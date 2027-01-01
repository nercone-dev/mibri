//! Pictures: pixels in rows.

use super::{Buffer, Device, Invocation, Resource};
use crate::error::{Error, Result};
use crate::ir::Value;
use crate::kernel::{Expr, Float, KernelType, Lift, Merge, Number, Vector2, Vector4, View, ViewMut};
use crate::support::Support;

/// A picture of `width` by `height` pixels in the memory of a device, row after
/// row from the top.
///
/// It is a buffer with a size. Kernels take it as `&Image<T>` or `&mut Image<T>`,
/// and get a [`Plane`] or [`PlaneMut`].
#[derive(Clone, Debug)]
pub struct Image<T> {
    pixels: Buffer<T>,
    width: u32,
    height: u32,
}

/// A pixel of four numbers from 0 to 255: red, green, blue, and how opaque it is.
pub type Rgba8 = Vector4<u8>;

impl<T: KernelType> Image<T> {
    fn count(width: u32, height: u32) -> Result<usize> {
        let count = usize::try_from(width as u64 * height as u64).ok().filter(|count| *count <= u32::MAX as usize);
        count.ok_or_else(|| Error::Invalid(format!("a picture of {width} by {height} has more pixels than kernels count")))
    }

    /// A picture whose pixels are zero.
    pub fn new(device: &Device, width: u32, height: u32) -> Result<Self> {
        Ok(Self { pixels: device.buffer(Self::count(width, height)?)?, width, height })
    }

    /// A picture with a copy of `pixels`, which are `width * height`.
    pub fn from_pixels(device: &Device, width: u32, height: u32, pixels: &[T]) -> Result<Self> {
        Self::from_buffer(device.buffer_from(pixels)?, width, height)
    }

    /// The elements of a buffer as a picture, which shares its memory.
    pub fn from_buffer(pixels: Buffer<T>, width: u32, height: u32) -> Result<Self> {
        if pixels.len() != Self::count(width, height)? {
            let length = pixels.len();
            return Err(Error::Invalid(format!("{length} pixels are no picture of {width} by {height}")));
        }
        Ok(Self { pixels, width, height })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The width and the height, as the size of a grid with an invocation for each
    /// pixel.
    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The pixels, row after row.
    pub fn pixels(&self) -> &Buffer<T> {
        &self.pixels
    }

    /// Copies the pixels to the host, after the work that was started before.
    pub fn read(&self) -> Result<Vec<T>> {
        self.pixels.read()
    }

    /// As [`Image::read`], for programs that cannot wait: see [`Buffer::read_async`].
    pub async fn read_async(&self) -> Result<Vec<T>> {
        self.pixels.read_async().await
    }

    /// Copies `width * height` pixels into the picture.
    pub fn write(&self, pixels: &[T]) -> Result<()> {
        self.pixels.write(pixels)
    }
}

impl<T: KernelType> Resource for Image<T> {
    type Read = Plane<T>;
    type Write = PlaneMut<T>;

    fn pass(&self, invocation: Invocation, writable: bool) -> Invocation {
        let invocation = if writable { invocation.write(&self.pixels) } else { invocation.read(&self.pixels) };
        invocation.value(self.width).value(self.height)
    }

    fn read() -> Plane<T> {
        Plane { pixels: View::parameter(), width: Support::value::<u32>(), height: Support::value::<u32>() }
    }

    fn write() -> PlaneMut<T> {
        PlaneMut { pixels: ViewMut::parameter(), width: Support::value::<u32>(), height: Support::value::<u32>() }
    }
}

/// A picture that a kernel reads.
#[derive(Debug)]
pub struct Plane<T> {
    pixels: View<T>,
    width: Expr<u32>,
    height: Expr<u32>,
}

/// A picture that a kernel reads and writes.
#[derive(Debug)]
pub struct PlaneMut<T> {
    pixels: ViewMut<T>,
    width: Expr<u32>,
    height: Expr<u32>,
}

macro_rules! plane {
    ($name:ident $view:ident) => {
        impl<T> Clone for $name<T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T> Copy for $name<T> {}

        impl<T: KernelType> $name<T> {
            pub fn width(self) -> Expr<u32> {
                self.width
            }

            pub fn height(self) -> Expr<u32> {
                self.height
            }

            /// The pixels, row after row: `pixels()[y * width + x]`.
            pub fn pixels(self) -> $view<T> {
                self.pixels
            }

            fn inside(self, x: Expr<u32>, y: Expr<u32>) -> Expr<bool> {
                x.lt(self.width) & y.lt(self.height)
            }

            /// The pixel at a position, or zero outside of the picture.
            pub fn get(self, x: impl Into<Expr<u32>>, y: impl Into<Expr<u32>>) -> T::Value {
                let (x, y) = (x.into(), y.into());
                // A column beyond the width would be a pixel of the next row.
                let index = self.inside(x, y).select(y * self.width + x, u32::MAX);
                self.pixels.get(index)
            }

            /// The pixel at a position, or the nearest one of the picture if the
            /// position is outside. A picture without pixels gives zero.
            pub fn nearest(self, x: impl Into<Expr<i32>>, y: impl Into<Expr<i32>>) -> T::Value {
                let clamp = |position: Expr<i32>, size: Expr<u32>| -> Expr<u32> {
                    // (As 64 bits: a size above 2^31 is no `i32`.)
                    let last = size.cast::<i64>() - 1;
                    position.cast::<i64>().clamp(0i64, last.max(0i64)).cast()
                };
                self.get(clamp(x.into(), self.width), clamp(y.into(), self.height))
            }
        }

        impl<T: Number, P: KernelType<Value = Vector4<Expr<T>>>> $name<P> {
            /// The colour at a place between pixels, mixed from the four around
            /// it, as floats. `(0.5, 0.5)` is the middle of the first pixel; places
            /// beyond the edge give the colour of the edge.
            pub fn sample<F: Float>(self, position: Vector2<Expr<F>>) -> Vector4<Expr<F>> {
                // (Held near the picture, where the parts below stay numbers.)
                let hold = |place: Expr<F>, size: Expr<u32>| (place - F::from_f64(0.5)).clamp(F::from_f64(-1.0), size.cast::<F>());
                let (x, y) = (hold(position.x, self.width), hold(position.y, self.height));
                let (left, top) = (x.floor(), y.floor());
                let (along, down) = (x - left, y - top);
                let (left, top): (Expr<i32>, Expr<i32>) = (left.cast(), top.cast());
                let pixel = |x: Expr<i32>, y: Expr<i32>| self.nearest(x, y).map(|part| part.cast::<F>());
                let upper = pixel(left, top) + (pixel(left + 1, top) - pixel(left, top)) * along;
                let lower = pixel(left, top + 1) + (pixel(left + 1, top + 1) - pixel(left, top + 1)) * along;
                upper + (lower - upper) * down
            }
        }
    };
}

plane!(Plane View);
plane!(PlaneMut ViewMut);

/// Which picture a variable is cannot depend on a value of the kernel
/// ([`Merge::places`]); its size is made of values like any other.
macro_rules! handle {
    ($name:ident $view:ident) => {
        impl<T> Merge for $name<T> {
            fn each(&mut self, visit: &mut dyn FnMut(&mut Value)) {
                self.width.each(visit);
                self.height.each(visit);
            }

            fn places(&self, visit: &mut dyn FnMut(u32)) {
                self.pixels.places(visit);
            }

            fn dead() -> Self {
                Self { pixels: $view::dead(), width: Expr::dead(), height: Expr::dead() }
            }
        }

        impl<T> Lift for $name<T> {
            type Kernel = Self;

            fn lift(self) -> Self {
                self
            }
        }
    };
}

handle!(Plane View);
handle!(PlaneMut ViewMut);

impl<T: KernelType> PlaneMut<T> {
    /// Writes the pixel at a position; outside of the picture nothing happens.
    pub fn set(self, x: impl Into<Expr<u32>>, y: impl Into<Expr<u32>>, pixel: impl Into<T::Value>) {
        let (x, y) = (x.into(), y.into());
        let index = self.inside(x, y).select(y * self.width + x, u32::MAX);
        self.pixels.set(index, pixel);
    }
}

/// Colours in kernels.
#[derive(Debug)]
pub struct Color;

impl Color {
    /// A colour of numbers from 0 to 255 as floats from 0 to 1.
    pub fn to_float(color: Vector4<Expr<u8>>) -> Vector4<Expr<f32>> {
        color.map(|part| part.cast::<f32>() * (1.0 / 255.0))
    }

    /// A colour of floats as numbers from 0 to 255, rounded; what is beyond 0 and
    /// 1 becomes 0 and 255.
    pub fn to_bytes(color: Vector4<Expr<f32>>) -> Vector4<Expr<u8>> {
        color.map(|part| (part.clamp(0.0, 1.0) * 255.0 + 0.5).cast())
    }

    /// How bright a colour looks (Rec. 709), from its red, green and blue.
    pub fn luma<F: Float>(color: Vector4<Expr<F>>) -> Expr<F> {
        color.x * F::from_f64(0.2126) + color.y * F::from_f64(0.7152) + color.z * F::from_f64(0.0722)
    }

    /// A part of a colour as it is stored for screens (sRGB), from the amount of
    /// light.
    pub fn encode<F: Float>(linear: Expr<F>) -> Expr<F> {
        let curve = linear.max(F::from_f64(0.0)).powf(Expr::new(F::from_f64(1.0 / 2.4))) * F::from_f64(1.055) - F::from_f64(0.055);
        linear.le(F::from_f64(0.0031308)).select(linear * F::from_f64(12.92), curve)
    }

    /// The amount of light of a part of a colour that is stored for screens
    /// (sRGB).
    pub fn decode<F: Float>(stored: Expr<F>) -> Expr<F> {
        let curve = ((stored + F::from_f64(0.055)) * F::from_f64(1.0 / 1.055)).max(F::from_f64(0.0)).powf(Expr::new(F::from_f64(2.4)));
        stored.le(F::from_f64(0.04045)).select(stored * F::from_f64(1.0 / 12.92), curve)
    }

    /// `over` on top of `under`: both have their colour multiplied by how opaque
    /// they are.
    pub fn over<F: Float>(over: Vector4<Expr<F>>, under: Vector4<Expr<F>>) -> Vector4<Expr<F>> {
        over + under * (Expr::new(F::from_f64(1.0)) - over.w)
    }
}
