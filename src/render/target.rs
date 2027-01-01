use crate::error::{Error, Result};
use crate::image::{Color, Image, Rgba8};
use crate::kernel::{Expr, Float4, KernelType, Vector4};

/// A type of pixels that triangles are drawn into.
pub trait Pixel: KernelType {
    /// A pixel as red, green, blue and how opaque it is, where 0 is nothing and 1
    /// is all.
    fn to_color(pixel: Self::Value) -> Vector4<Expr<f32>>;

    /// The pixel that holds such a colour.
    fn from_color(color: Vector4<Expr<f32>>) -> Self::Value;
}

impl Pixel for Rgba8 {
    fn to_color(pixel: Vector4<Expr<u8>>) -> Vector4<Expr<f32>> {
        Color::to_float(pixel)
    }

    /// Rounded; what is beyond 0 and 1 becomes 0 and 255.
    fn from_color(color: Vector4<Expr<f32>>) -> Vector4<Expr<u8>> {
        Color::to_bytes(color)
    }
}

impl Pixel for Float4 {
    fn to_color(pixel: Vector4<Expr<f32>>) -> Vector4<Expr<f32>> {
        pixel
    }

    fn from_color(color: Vector4<Expr<f32>>) -> Vector4<Expr<f32>> {
        color
    }
}

/// What triangles are drawn into: a picture of colours, and one of depths for
/// triangles that hide each other.
///
/// A depth is a number from 0 (nearest) to 1.
#[derive(Clone, Debug)]
pub struct Target<P> {
    color: Image<P>,
    depth: Option<Image<f32>>,
}

impl<P: Pixel> Target<P> {
    /// The most pixels along each side.
    pub const LIMIT: u32 = 1 << 16;

    /// A target without depths. It shares the memory of the picture.
    pub fn new(color: &Image<P>) -> Result<Self> {
        if color.width().max(color.height()) > Self::LIMIT {
            let (width, height) = (color.width(), color.height());
            return Err(Error::Invalid(format!(
                "triangles are drawn into at most {0} by {0} pixels, not {width} by {height}",
                Self::LIMIT
            )));
        }
        Ok(Self { color: color.clone(), depth: None })
    }

    /// A target with a depth for each pixel.
    pub fn with_depth(color: &Image<P>, depth: &Image<f32>) -> Result<Self> {
        if color.size() != depth.size() {
            let (color, depth) = (color.size(), depth.size());
            return Err(Error::Invalid(format!("the colours are {color:?} pixels, and the depths {depth:?}")));
        }
        Ok(Self { depth: Some(depth.clone()), ..Self::new(color)? })
    }

    pub fn color(&self) -> &Image<P> {
        &self.color
    }

    pub fn depth(&self) -> Option<&Image<f32>> {
        self.depth.as_ref()
    }

    /// Sets every pixel to `color`, and every depth to `depth`: 1 is the farthest.
    pub fn clear(&self, color: P, depth: f32) -> Result<()> {
        self.color.pixels().fill(color)?;
        self.depth.iter().try_for_each(|depths| depths.pixels().fill(depth))
    }
}
