//! Operations on interleaved camera and display pixels.

use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::kernel::{Global, UInt4};
use mibri_macros::{function, kernel};

/// Full-range Rec. 601 luma of an image of interleaved bytes.
///
/// The result is one byte per pixel, `(299 R + 587 G + 114 B + 500) / 1000`
/// with integer division. The channels are used as stored, without a change
/// of transfer function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Luma {
    width: u32,
    height: u32,
    order: PixelOrder,
    strides: [u32; 2],
    blend: bool,
}

impl Luma {
    /// Tightly packed rows. Any alpha channel is ignored.
    pub const fn new(width: u32, height: u32, order: PixelOrder) -> Self {
        Self { width, height, order, strides: [width.saturating_mul(order.bytes()), width], blend: false }
    }

    /// Bytes between successive rows in the input and output.
    pub const fn strides(self, input: u32, output: u32) -> Self {
        Self { strides: [input, output], ..self }
    }

    /// Composite straight (unassociated) alpha over white before computing
    /// luma. Each channel is rounded to the nearest byte first. Pixels
    /// without alpha are opaque.
    pub const fn over_white(self) -> Self {
        Self { blend: true, ..self }
    }

    /// Write the luma, leaving row padding untouched. The images must fit
    /// in disjoint buffers or slices and have positive dimensions.
    pub fn record(&self, commands: &mut Commands, input: &Buffer<u8>, output: &Buffer<u8>) -> Result<()> {
        let [src, dst] = self.strides;
        let bytes = self.order.bytes();
        let Some(input_size) = self.span(src, bytes, input.len()) else {
            return Err(Error::Invalid("the image does not fit its input rows or buffer".to_owned()));
        };
        let Some(output_size) = self.span(dst, 1, output.len()) else {
            return Err(Error::Invalid("the image does not fit its output rows or buffer".to_owned()));
        };
        let (input, output) = (input.slice(..input_size), output.slice(..output_size));
        if input.overlaps(&output) {
            return Err(Error::Invalid("luma cannot overwrite its source".to_owned()));
        }
        let blue = matches!(self.order, PixelOrder::BGR | PixelOrder::BGRA);
        let blend = self.blend && bytes == 4;
        let flat = src == self.width * bytes && dst == self.width;
        let size = if flat { [output_size as u32, 1] } else { [self.width, self.height] };
        // On Metal a vector read and a single whole-word write share
        // the indexing cost across four pixels. Both ends must align.
        if cfg!(target_endian = "little")
            && flat
            && bytes == 4
            && commands.device().info().backend == BackendKind::Metal
            && let Ok(pixels) = input.cast::<UInt4>()
            && let Ok(packed) = output.cast::<u32>()
        {
            commands.dispatch(Self::four(blue, blend, &pixels, &packed), packed.len() as u32)?;
            return Ok(());
        }
        // One load per pixel where all rows start on word boundaries.
        let kernel = if cfg!(target_endian = "little")
            && bytes == 4
            && src.is_multiple_of(4)
            && let Ok(words) = input.cast::<u32>()
        {
            Self::words(blue, blend, flat, &words, src / 4, &output, dst)
        } else {
            Self::bytes(blue, blend, bytes, &input, src, &output, dst)
        };
        commands.dispatch(kernel, size)?;
        Ok(())
    }

    /// The bytes from the first pixel to the last, if the image fits into `length` of them.
    fn span(&self, stride: u32, channels: u32, length: usize) -> Option<usize> {
        let row = self.width.checked_mul(channels)?;
        let end = self.height.checked_sub(1)?.checked_mul(stride)?.checked_add(row)? as usize;
        (row != 0 && stride >= row && end <= length).then_some(end)
    }

    /// A channel over white.
    #[function]
    fn channel(value: u32, alpha: u32) -> u32 {
        // Divide by 255 exactly on 0..=65152, without a wide product.
        let n = value * alpha + 255 * (255 - alpha) + 127;
        (n + 1 + (n >> 8)) >> 8
    }

    /// The luma of a pixel. The first and third channels are blue and red if `blue` is set, and the
    /// other way round if not.
    #[function]
    fn pixel(#[constant] blue: bool, #[constant] blend: bool, a: u32, g: u32, b: u32, alpha: u32) -> u8 {
        let first = if blend { Luma::channel(a, alpha) } else { a };
        let green = if blend { Luma::channel(g, alpha) } else { g };
        let last = if blend { Luma::channel(b, alpha) } else { b };
        let red = if blue { last } else { first };
        let blue = if blue { first } else { last };
        // First divide by 8, then by 125. For n <= 31937, n * 67109
        // fits in u32 and 67109 * 125 - 2^23 = 17. Since 17 * n < 2^23
        // the excess is less than 1/125 and the quotient is exact.
        let n = (299 * red + 587 * green + 114 * blue + 500) >> 3;
        ((n * 67109) >> 23) as u8
    }

    /// The luma of a pixel in a little-endian word.
    #[function]
    fn word(#[constant] blue: bool, #[constant] blend: bool, pixel: u32) -> u32 {
        let p = if blend { over_opaque(pixel, 0xffffffffu32) } else { pixel };
        Luma::pixel(blue, false, p & 255, (p >> 8) & 255, (p >> 16) & 255, 255u32) as u32
    }

    /// Four pixels at a time, for images without gaps.
    #[kernel(workgroup = 256)]
    fn four(#[constant] blue: bool, #[constant] blend: bool, input: &[UInt4], out: &mut [u32]) {
        let i = Global::id().x;
        let p = input[i];
        out[i] = Luma::word(blue, blend, p.x)
            | (Luma::word(blue, blend, p.y) << 8)
            | (Luma::word(blue, blend, p.z) << 16)
            | (Luma::word(blue, blend, p.w) << 24);
    }

    /// Pixels of four bytes, on word boundaries.
    #[kernel]
    fn words(
        #[constant] blue: bool,
        #[constant] blend: bool,
        #[constant] flat: bool,
        input: &[u32],
        src: u32,
        out: &mut [u8],
        dst: u32,
    ) {
        let id = Global::id();
        let i = if flat { id.x } else { id.y * src + id.x };
        let j = if flat { id.x } else { id.y * dst + id.x };
        out[j] = Luma::word(blue, blend, input[i]) as u8;
    }

    /// Pixels of any order and stride.
    #[kernel]
    fn bytes(
        #[constant] blue: bool,
        #[constant] blend: bool,
        #[constant] channels: u32,
        input: &[u8],
        src: u32,
        out: &mut [u8],
        dst: u32,
    ) {
        let id = Global::id();
        let i = id.y * src + id.x * channels;
        let alpha = if blend { input[i + 3] as u32 } else { 255u32 };
        out[id.y * dst + id.x] =
            Luma::pixel(blue, blend, input[i] as u32, input[i + 1] as u32, input[i + 2] as u32, alpha);
    }
}

/// Channels of a pixel in memory, one byte each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelOrder {
    /// Red, green, blue.
    RGB,
    /// Blue, green, red.
    BGR,
    /// Red, green, blue, alpha.
    RGBA,
    /// Blue, green, red, alpha.
    BGRA,
}

impl PixelOrder {
    const fn bytes(self) -> u32 {
        match self {
            Self::RGB | Self::BGR => 3,
            Self::RGBA | Self::BGRA => 4,
        }
    }
}

/// Composite one straight-alpha pixel over an opaque pixel in a kernel.
/// Both are packed in the same order, with alpha in the top byte and
/// three color channels in the lower bytes. The background alpha is
/// ignored. Blending uses the stored values and rounds to nearest.
///
/// For example, a kernel can write
/// `out[i] = over_opaque(foreground[i], background[i]);`.
#[function]
pub fn over_opaque(front: u32, back: u32) -> u32 {
    // Two 16-bit sums fit in one word. Each is at most 255² + 128,
    // and adding its high byte still cannot carry to the other half.
    let mask = 0x00ff00ffu32;
    let alpha = front >> 24;
    let rest = 255 - alpha;
    let pair = (front & mask) * alpha + (back & mask) * rest + 0x00800080;
    let middle = ((front >> 8) & 255) * alpha + ((back >> 8) & 255) * rest + 128;
    let pair = ((pair + ((pair >> 8) & mask)) >> 8) & mask;
    let middle = (middle + (middle >> 8)) & 0xff00;
    0xff000000u32 | pair | middle
}
