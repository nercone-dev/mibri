//! The bits of texels in each format.
//!
//! Textures that kernels sample have any format, which is only known when the kernel runs
//! ([`Texels::decode_any`]). Everything else is made for one format.

use super::Texels;
use crate::ir::CompareOp;
use crate::kernel::{
    Element, Expr, Float3, Float4, KernelType, Language, PointerValue, UInt2, UInt4, Value, Variable, Vector, View,
    float2, float3, float4,
};
use crate::support::Cast;
use crate::texture::TextureFormat;
use half::f16;
use mibri_macros::function;

impl Cast<u32> for TextureFormat {
    type Output = u32;

    fn cast_to(self) -> u32 {
        self as u32
    }
}

/// Channels, and texels of any format.
impl Texels {
    /// How far to the left a channel is in the number that it and others make in
    /// memory: `of` channels of `bits`, of which this is number `channel`.
    const fn channel_shift(channel: u32, of: u32, bits: u32) -> u32 {
        // (Only processors come with their first byte at the high end.)
        if cfg!(target_endian = "little") { channel * bits } else { (of - 1 - channel) * bits }
    }

    /// The value from 0 to 1 of a channel in a word with `of` channels of eight bits.
    #[function]
    fn unorm(word: u32, #[constant] channel: u32, #[constant] of: u32) -> f32 {
        ((word >> Texels::channel_shift(channel, of, 8)) & 255) as f32 * (1.0 / 255.0)
    }

    #[function]
    fn unorm_code(value: f32) -> u32 {
        (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
    }

    /// A channel in a word with `of` channels of 16 bits.
    #[function]
    fn half(word: u32, #[constant] channel: u32, #[constant] of: u32) -> f32 {
        (((word >> Texels::channel_shift(channel, of, 16)) & 0xffff) as u16).bitcast::<f16>() as f32
    }

    #[function]
    fn half_code(value: f32) -> u32 {
        (value as f16).bitcast::<u16>() as u32
    }

    /// The linear value of a channel in a word with four channels of sRGB.
    #[function]
    fn linear_of_code(descriptor: &[u32], word: u32, #[constant] channel: u32) -> f32 {
        descriptor[Texels::LINEAR + ((word >> Texels::channel_shift(channel, 4, 8)) & 255)].bitcast::<f32>()
    }

    /// The texel `offset` bytes into a texture, whose format is only known when the kernel
    /// runs.
    #[function]
    pub(super) fn decode_any(descriptor: &[u32], offset: u32) -> Float4 {
        let size = descriptor[Texels::TEXEL_SIZE];
        let format = descriptor[Texels::FORMAT];
        let start = Texels::address(descriptor) + offset as u64;
        let mut texel = float4(0.0, 0.0, 0.0, 1.0);
        if size <= 4 {
            // Texels smaller than a word are read as the word around them.
            // SAFETY: the caller gives the offset of a texel. A level takes whole vectors.
            let words = unsafe { PointerValue::<u32>::from_address(start & !3u64.constant()).view(1) };
            let before = start as u32 & 3;
            let bytes = if host!(cfg!(target_endian = "little")) { before } else { 4 - size - before };
            let word = words[0] >> (bytes * 8);
            if format == TextureFormat::R8Unorm as u32 {
                texel.x = Texels::unorm(word, 0, 1);
            } else if format == TextureFormat::RG8Unorm as u32 {
                texel.xy = float2(Texels::unorm(word, 0, 2), Texels::unorm(word, 1, 2));
            } else if format == TextureFormat::R16Float as u32 {
                texel.x = Texels::half(word, 0, 1);
            } else if format == TextureFormat::RG16Float as u32 {
                texel.xy = float2(Texels::half(word, 0, 2), Texels::half(word, 1, 2));
            } else if format == TextureFormat::R32Float as u32 || format == TextureFormat::Depth32Float as u32 {
                texel.x = word.bitcast::<f32>();
            } else {
                // Four bytes, perhaps sRGB, perhaps with blue first.
                let srgb =
                    format == TextureFormat::RGBA8UnormSRGB as u32 || format == TextureFormat::BGRA8UnormSRGB as u32;
                let mut color = float3(0.0, 0.0, 0.0);
                if srgb {
                    color = float3(
                        Texels::linear_of_code(descriptor, word, 0),
                        Texels::linear_of_code(descriptor, word, 1),
                        Texels::linear_of_code(descriptor, word, 2),
                    );
                } else {
                    color = float3(Texels::unorm(word, 0, 4), Texels::unorm(word, 1, 4), Texels::unorm(word, 2, 4));
                }
                let blue_first =
                    format == TextureFormat::BGRA8Unorm as u32 || format == TextureFormat::BGRA8UnormSRGB as u32;
                texel.xyz = blue_first.select::<Float3>(color.zyx, color);
                texel.w = Texels::unorm(word, 3, 4);
            }
        } else {
            // SAFETY: as above.
            let words = unsafe { PointerValue::<u32>::from_address(start).view(size / 4) };
            let (first, second) = (words[0], words[1]);
            if format == TextureFormat::RGBA16Float as u32 {
                texel = float4(
                    Texels::half(first, 0, 2),
                    Texels::half(first, 1, 2),
                    Texels::half(second, 0, 2),
                    Texels::half(second, 1, 2),
                );
            } else {
                texel.xy = float2(first.bitcast::<f32>(), second.bitcast::<f32>());
                if format == TextureFormat::RGBA32Float as u32 {
                    texel.zw = float2(words[2].bitcast::<f32>(), words[3].bitcast::<f32>());
                }
            }
        }
        texel
    }
}

/// Texels of a format that is known while the kernel is built.
impl Texels {
    /// Writes the texel at an address.
    pub fn encode(format: TextureFormat, address: Expr<u64>, color: Value<Float4>) {
        Self::encode_at(format, address, 0u32.constant(), color);
    }

    /// Writes the texel with a number, counted from the address of the first.
    /// Faster than [`encode`](Self::encode) with an address for each lane, which a
    /// processor computes with twice the bits.
    pub fn encode_at(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>, color: Value<Float4>) {
        Self::set_words(format, texels, index, &Self::pack(format, color));
    }

    /// Reads the texel with a number, see [`encode_at`](Self::encode_at).
    pub fn decode_at(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>) -> Value<Float4> {
        Self::unpack(format, &Self::get_words(format, texels, index))
    }

    /// Copies the texel at the address `texel` to the place with a number, see
    /// [`encode_at`](Self::encode_at).
    pub fn repeat_at(format: TextureFormat, texel: Expr<u64>, texels: Expr<u64>, index: Expr<u32>) {
        Self::set_words(format, texels, index, &Self::get_words(format, texel, 0u32.constant()));
    }

    /// A colour with the precision it has after it was written, without the way
    /// through its bits: this runs for every triangle that blends.
    pub fn round(format: TextureFormat, color: Value<Float4>) -> Value<Float4> {
        let step = |value: Expr<f32>| (value * 255.0 + 0.5).floor() * (1.0 / 255.0);
        let half = |value: Expr<f32>| {
            // Leaves the 11 digits of a half ("A floating-point technique for
            // extending the available precision", Dekker 1971). What is too
            // large for one becomes infinite, as it does in memory.
            let rounded = Language::precise(|| {
                let large = value * 8193.0;
                large - (large - value)
            });
            // Below 2^-14 its steps get no smaller: they are those of `f32` from 0.5 on.
            let size = value.abs();
            let small = Language::precise(|| (size + 0.5) - 0.5);
            let small = value.compare(CompareOp::Lt, 0.0).select::<f32>(-small, small);
            let rounded = size.compare(CompareOp::Lt, 6.103_515_6e-5).select::<f32>(small, rounded);
            size.compare(CompareOp::Lt, 65520.0).select::<f32>(rounded, value * f32::INFINITY)
        };
        let rounded: Value<Float4> = match format {
            _ if format.is_srgb() => color.xyz().map(Self::round_srgb).extend(step(color.w())),
            _ if format.is_unorm() => color.map(step),
            TextureFormat::R16Float | TextureFormat::RG16Float | TextureFormat::RGBA16Float => color.map(half),
            _ => color,
        };
        // Channels that the format does not have.
        let (zero, one) = (0.0f32.constant(), 1.0f32.constant());
        match format {
            TextureFormat::R8Unorm
            | TextureFormat::R16Float
            | TextureFormat::R32Float
            | TextureFormat::Depth32Float => Vector([rounded.x(), zero, zero, one]),
            TextureFormat::RG8Unorm | TextureFormat::RG16Float | TextureFormat::RG32Float => {
                Vector([rounded.x(), rounded.y(), zero, one])
            }
            _ => rounded,
        }
    }

    /// The words of a texel. Formats of less than a word use its low bits.
    fn pack(format: TextureFormat, color: Value<Float4>) -> Vec<Expr<u32>> {
        let [x, y, z, w] = color.0;
        let bytes = |values: [Expr<f32>; 4]| {
            let [x, y, z, w] = values.map(Self::unorm_code);
            let [a, b, c, d] = [0, 1, 2, 3].map(|channel| Self::channel_shift(channel, 4, 8));
            vec![x << a | y << b | z << c | w << d]
        };
        let halves = |x: Expr<f32>, y: Expr<f32>| {
            Self::half_code(x) << Self::channel_shift(0, 2, 16) | Self::half_code(y) << Self::channel_shift(1, 2, 16)
        };
        let bits = |value: Expr<f32>| value.bitcast::<u32>();
        let srgb = |value: Expr<f32>| Self::srgb_from_linear(value.clamp(0.0, 1.0));
        match format {
            TextureFormat::R8Unorm => vec![Self::unorm_code(x)],
            TextureFormat::RG8Unorm => {
                vec![
                    Self::unorm_code(x) << Self::channel_shift(0, 2, 8)
                        | Self::unorm_code(y) << Self::channel_shift(1, 2, 8),
                ]
            }
            TextureFormat::RGBA8Unorm => bytes([x, y, z, w]),
            TextureFormat::RGBA8UnormSRGB => bytes([srgb(x), srgb(y), srgb(z), w]),
            TextureFormat::BGRA8Unorm => bytes([z, y, x, w]),
            TextureFormat::BGRA8UnormSRGB => bytes([srgb(z), srgb(y), srgb(x), w]),
            TextureFormat::R16Float => vec![Self::half_code(x)],
            TextureFormat::RG16Float => vec![halves(x, y)],
            TextureFormat::RGBA16Float => vec![halves(x, y), halves(z, w)],
            TextureFormat::R32Float | TextureFormat::Depth32Float => vec![bits(x)],
            TextureFormat::RG32Float => vec![bits(x), bits(y)],
            TextureFormat::RGBA32Float => vec![bits(x), bits(y), bits(z), bits(w)],
        }
    }

    /// The colour in the words of a texel, see [`pack`](Self::pack).
    fn unpack(format: TextureFormat, words: &[Expr<u32>]) -> Value<Float4> {
        let byte = |channel: u32| Self::unorm(words[0], channel, 4);
        let half = |i: usize, channel: u32| Self::half(words[i], channel, 2);
        let float = |i: usize| words[i].bitcast::<f32>();
        let srgb = |channel: u32| Self::linear_from_srgb(byte(channel));
        match format {
            TextureFormat::R8Unorm => float4(Self::unorm(words[0], 0, 1), 0.0, 0.0, 1.0),
            TextureFormat::RG8Unorm => float4(Self::unorm(words[0], 0, 2), Self::unorm(words[0], 1, 2), 0.0, 1.0),
            TextureFormat::RGBA8Unorm => float4(byte(0), byte(1), byte(2), byte(3)),
            TextureFormat::RGBA8UnormSRGB => float4(srgb(0), srgb(1), srgb(2), byte(3)),
            TextureFormat::BGRA8Unorm => float4(byte(2), byte(1), byte(0), byte(3)),
            TextureFormat::BGRA8UnormSRGB => float4(srgb(2), srgb(1), srgb(0), byte(3)),
            TextureFormat::R16Float => float4(Self::half(words[0], 0, 1), 0.0, 0.0, 1.0),
            TextureFormat::RG16Float => float4(half(0, 0), half(0, 1), 0.0, 1.0),
            TextureFormat::RGBA16Float => float4(half(0, 0), half(0, 1), half(1, 0), half(1, 1)),
            TextureFormat::R32Float | TextureFormat::Depth32Float => float4(float(0), 0.0, 0.0, 1.0),
            TextureFormat::RG32Float => float4(float(0), float(1), 0.0, 1.0),
            TextureFormat::RGBA32Float => float4(float(0), float(1), float(2), float(3)),
        }
    }

    /// Writes the words of a texel, see [`pack`](Self::pack).
    fn set_words(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>, words: &[Expr<u32>]) {
        // SAFETY: the caller gives the number of a texel that exists.
        unsafe {
            Language::unchecked(|| match format.size() {
                1 => Self::elements::<u8>(texels).at(index).set(words[0].cast::<u8>()),
                2 => Self::elements::<u16>(texels).at(index).set(words[0].cast::<u16>()),
                4 => Self::elements::<u32>(texels).at(index).set(words[0]),
                8 => Self::elements::<UInt2>(texels).at(index).set(Vector([words[0], words[1]])),
                _ => Self::elements::<UInt4>(texels).at(index).set(Vector([words[0], words[1], words[2], words[3]])),
            });
        }
    }

    /// The words of the texel with a number, see [`pack`](Self::pack).
    fn get_words(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>) -> Vec<Expr<u32>> {
        // SAFETY: the caller gives the number of a texel that exists.
        unsafe {
            Language::unchecked(|| match format.size() {
                1 => vec![Self::elements::<u8>(texels).at(index).get().cast::<u32>()],
                2 => vec![Self::elements::<u16>(texels).at(index).get().cast::<u32>()],
                4 => vec![Self::elements::<u32>(texels).at(index).get()],
                8 => Self::elements::<UInt2>(texels).at(index).get().0.to_vec(),
                _ => Self::elements::<UInt4>(texels).at(index).get().0.to_vec(),
            })
        }
    }

    /// The texels of a format from an address on, as elements of a view.
    ///
    /// # Safety
    ///
    /// Only texels that exist may be reached.
    unsafe fn elements<T: Element>(texels: Expr<u64>) -> View<T> {
        // SAFETY: passed on to the caller.
        unsafe { PointerValue::from_address(texels).view(u32::MAX) }
    }
}
