//! Textures as plain memory, for backends without texture hardware: their
//! layout, and the kernel code that decodes, filters and encodes them.

use crate::ir::{CompareOp, TextureShape};
use crate::kernel::{
    Cast, Element, Expr, Float2, Float3, Float4, IntoValue, KernelType, Language, PointerValue, Shader, UInt2, UInt4,
    Variable, Vector, View,
};
use crate::texture::{AddressMode, Filter, SamplerDescriptor, TextureDescriptor, TextureFormat};
use half::f16;
use mibri_macros::function;
use std::sync::LazyLock;

type Value<T> = <T as KernelType>::Value;

impl Cast<u32> for TextureFormat {
    type Output = u32;

    fn cast_to(self) -> u32 {
        self as u32
    }
}

impl Cast<u32> for AddressMode {
    type Output = u32;

    fn cast_to(self) -> u32 {
        self as u32
    }
}

/// Reads and writes textures that are plain memory.
///
/// A texture handle is the address of a descriptor of [`Texels::WORDS`] `u32`:
/// the address of the texels (two words), width, height, depth or layers,
/// levels, format, bytes per texel, the byte offset of each level, and the
/// linear value of each of the 256 codes of sRGB. Within a level texels are packed row after row, layer after
/// layer. A sampler handle is the address of eight words.
pub struct Texels;

impl Texels {
    const LEVELS: u32 = 16;
    const OFFSETS: u32 = 8;
    const SRGB: u32 = Self::OFFSETS + Self::LEVELS;
    const WORDS: u32 = Self::SRGB + 256;
    const SAMPLER_WORDS: u32 = 8;

    /// The bytes all levels take, and the offset of each.
    pub fn layout(texture: &TextureDescriptor) -> (u64, Vec<u64>) {
        let mut size = 0;
        let offsets = (0..texture.levels)
            .map(|level| {
                let offset = size;
                size += texture.level_size(level);
                // Kernels read texels as whole words.
                size = size.next_multiple_of(16);
                offset
            })
            .collect();
        (size, offsets)
    }

    pub fn descriptor(texture: &TextureDescriptor, address: u64) -> Vec<u32> {
        let (_, offsets) = Self::layout(texture);
        let mut words = vec![
            address as u32,
            (address >> 32) as u32,
            texture.width,
            texture.height,
            texture.depth,
            texture.levels,
            texture.format as u32,
            texture.format.size(),
        ];
        words.extend(offsets.iter().map(|o| *o as u32));
        words.resize(Self::SRGB as usize, 0);
        static LINEAR: LazyLock<[u32; 256]> =
            LazyLock::new(|| std::array::from_fn(|code| Texels::linear_from_srgb(code as f32 / 255.0).to_bits()));
        words.extend(*LINEAR);
        words
    }

    pub fn sampler_descriptor(sampler: &SamplerDescriptor) -> Vec<u32> {
        let filter = |f: Filter| (f == Filter::Linear) as u32;
        let mode = |m: AddressMode| m as u32;
        vec![
            filter(sampler.minify),
            filter(sampler.magnify),
            filter(sampler.mipmap),
            mode(sampler.address[0]),
            mode(sampler.address[1]),
            mode(sampler.address[2]),
            sampler.levels.0.to_bits(),
            sampler.levels.1.to_bits(),
        ]
    }

    /// The transfer function of sRGB, IEC 61966-2-1.
    pub fn linear_from_srgb(value: f32) -> f32 {
        if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
    }

    fn words(handle: Expr<u64>, length: u32) -> View<u32> {
        // SAFETY: handles are made by `Texture` and `Sampler`, which the
        // invocation keeps alive, with at least this many words.
        unsafe { PointerValue::from_address(handle).view(length) }
    }

    fn data(descriptor: View<u32>) -> Expr<u64> {
        let (low, high) = (descriptor.at(0).get(), descriptor.at(1).get());
        low.cast::<u64>() | high.cast::<u64>() << 32
    }

    pub(crate) fn size(handle: Expr<u64>) -> [Expr<u32>; 4] {
        let descriptor = Self::words(handle, Self::WORDS);
        std::array::from_fn(|i| descriptor.at(2 + i).get())
    }

    /// How far to the left a channel is in the number that it and others make in
    /// memory: `of` channels of `bits`, of which this is number `channel`.
    const fn place(channel: u32, of: u32, bits: u32) -> u32 {
        // (Only processors come with their first byte at the high end.)
        if cfg!(target_endian = "little") { channel * bits } else { (of - 1 - channel) * bits }
    }

    #[function]
    fn unorm(word: u32, shift: u32) -> f32 {
        ((word >> shift) & 255) as f32 * (1.0 / 255.0)
    }

    #[function]
    fn half(word: u32, shift: u32) -> f32 {
        (((word >> shift) & 0xffff) as u16).bitcast::<f16>() as f32
    }

    #[function]
    fn srgb(descriptor: &[u32], word: u32, shift: u32) -> f32 {
        descriptor[Texels::SRGB + ((word >> shift) & 255)].bitcast::<f32>()
    }

    /// The texel `offset` bytes into the texture.
    #[function]
    fn decode(descriptor: &[u32], offset: u32) -> Float4 {
        let size = descriptor[7];
        let format = descriptor[6];
        let start = Texels::data(descriptor) + offset as u64;
        let mut texel = float4(0.0, 0.0, 0.0, 1.0);
        if size <= 4 {
            // Texels smaller than a word are read as the word around them.
            let words = unsafe { PointerValue::<u32>::from_address(start & !3u64.constant()).view(1) };
            let before = start as u32 & 3;
            let bytes = if host!(cfg!(target_endian = "little")) { before } else { 4 - size - before };
            let word = words[0] >> (bytes * 8);
            if format == TextureFormat::R8Unorm as u32 {
                texel.x = Texels::unorm(word, 0);
            } else if format == TextureFormat::RG8Unorm as u32 {
                texel.xy = float2(
                    Texels::unorm(word, host!(Texels::place(0, 2, 8))),
                    Texels::unorm(word, host!(Texels::place(1, 2, 8))),
                );
            } else if format == TextureFormat::R16Float as u32 {
                texel.x = Texels::half(word, 0);
            } else if format == TextureFormat::RG16Float as u32 {
                texel.xy = float2(
                    Texels::half(word, host!(Texels::place(0, 2, 16))),
                    Texels::half(word, host!(Texels::place(1, 2, 16))),
                );
            } else if format == TextureFormat::R32Float as u32 || format == TextureFormat::Depth32Float as u32 {
                texel.x = word.bitcast::<f32>();
            } else {
                // Four bytes, perhaps sRGB, perhaps with blue first.
                let srgb =
                    format == TextureFormat::RGBA8UnormSRGB as u32 || format == TextureFormat::BGRA8UnormSRGB as u32;
                let mut color = float3(0.0, 0.0, 0.0);
                if srgb {
                    color = float3(
                        Texels::srgb(descriptor, word, host!(Texels::place(0, 4, 8))),
                        Texels::srgb(descriptor, word, host!(Texels::place(1, 4, 8))),
                        Texels::srgb(descriptor, word, host!(Texels::place(2, 4, 8))),
                    );
                } else {
                    color = float3(
                        Texels::unorm(word, host!(Texels::place(0, 4, 8))),
                        Texels::unorm(word, host!(Texels::place(1, 4, 8))),
                        Texels::unorm(word, host!(Texels::place(2, 4, 8))),
                    );
                }
                let blue_first =
                    format == TextureFormat::BGRA8Unorm as u32 || format == TextureFormat::BGRA8UnormSRGB as u32;
                texel.xyz = blue_first.select::<Float3>(color.zyx, color);
                texel.w = Texels::unorm(word, host!(Texels::place(3, 4, 8)));
            }
        } else {
            let words = unsafe { PointerValue::<u32>::from_address(start).view(size / 4) };
            let (first, second) = (words[0], words[1]);
            if format == TextureFormat::RGBA16Float as u32 {
                texel = float4(
                    Texels::half(first, host!(Texels::place(0, 2, 16))),
                    Texels::half(first, host!(Texels::place(1, 2, 16))),
                    Texels::half(second, host!(Texels::place(0, 2, 16))),
                    Texels::half(second, host!(Texels::place(1, 2, 16))),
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

    #[function]
    fn offset(descriptor: &[u32], x: u32, y: u32, z: u32, level: u32) -> u32 {
        let width = (descriptor[2] >> level).max(1);
        let height = (descriptor[3] >> level).max(1);
        descriptor[Texels::OFFSETS + level.min(Texels::LEVELS - 1)] + ((z * height + y) * width + x) * descriptor[7]
    }

    /// One texel; zero outside.
    #[function]
    pub fn load(handle: u64, #[constant] volume: bool, x: u32, y: u32, z: u32, level: u32) -> Float4 {
        let descriptor = Texels::words(handle, Texels::WORDS);
        let shift = level.min(31);
        let depth = if volume { (descriptor[4] >> shift).max(1) } else { descriptor[4] };
        let inside = level < descriptor[5]
            && x < (descriptor[2] >> shift).max(1)
            && y < (descriptor[3] >> shift).max(1)
            && z < depth;
        let mut texel = float4(0.0, 0.0, 0.0, 0.0);
        if inside {
            texel = Texels::decode(descriptor, Texels::offset(descriptor, x, y, z, level));
        }
        texel
    }

    /// Writes a texel of the first level, which must exist.
    #[function]
    pub fn store(handle: u64, x: u32, y: u32, color: Float4) {
        let descriptor = Texels::words(handle, Texels::WORDS);
        let address = Texels::data(descriptor) + Texels::offset(descriptor, x, y, 0, 0) as u64;
        let format = descriptor[6];
        #[unroll]
        for candidate in TextureFormat::ALL {
            if candidate.is_storage() {
                if format == candidate as u32 {
                    Texels::encode(candidate, address, color);
                }
            }
        }
    }

    #[function]
    fn unorm_code(value: f32) -> u32 {
        (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
    }

    /// The third or fifth root of a positive number, to four digits: from a
    /// third or fifth of its exponent, with one step of Halley's method.
    #[function]
    fn root(x: f32, #[constant] degree: u32) -> f32 {
        let part = 1.0 / degree as f32;
        let start = (x.bitcast::<i32>() as f32 * part + (1.0 - part) * 126.955 * 8_388_608.0) as i32;
        let r = start.bitcast::<f32>();
        let square = r * r;
        let power = if degree == 3 { square * r } else { square * square * r };
        let (less, more) = (degree as f32 - 1.0, degree as f32 + 1.0);
        r * ((power * less + x * more) / (power * more + x * less))
    }

    /// The sRGB value of a linear one from 0 to 1. It is off by three thousandths of a code
    /// of eight bits at most, for a tenth of the work that the exact function takes. (Beside
    /// the rounding to a code, Direct3D allows graphics cards a tenth.)
    #[function]
    fn srgb_from_linear(value: f32) -> f32 {
        let half = value.sqrt();
        // x^(5/12) = x^(1/4) * x^(1/6)
        let curve = half.sqrt() * Texels::root(half, 3) * 1.055 - 0.055;
        (value <= 0.0031308).select::<f32>(value * 12.92, curve)
    }

    /// The same as [`linear_from_srgb`](Self::linear_from_srgb), in a kernel and to four digits.
    #[function]
    fn linear(value: f32) -> f32 {
        let base = (value + 0.055) / 1.055;
        // x^2.4 = x^2 * (x^2)^(1/5)
        let square = base * base;
        (value <= 0.04045).select::<f32>(value / 12.92, square * Texels::root(square, 5))
    }

    /// The linear value of the code of sRGB nearest to one from 0 to 1.
    #[function]
    fn round_srgb(value: f32) -> f32 {
        let code = (Texels::srgb_from_linear(value) * 255.0 + 0.5).floor() * (1.0 / 255.0);
        Texels::linear(code)
    }

    #[function]
    fn half_code(value: f32) -> u32 {
        (value as f16).bitcast::<u16>() as u32
    }

    /// The words of a texel. Formats of less than a word use its low bits.
    fn pack(format: TextureFormat, color: Value<Float4>) -> Vec<Expr<u32>> {
        let [x, y, z, w] = color.0;
        let bytes = |values: [Expr<f32>; 4]| {
            let [x, y, z, w] = values.map(Self::unorm_code);
            let [a, b, c, d] = [0, 1, 2, 3].map(|channel| Self::place(channel, 4, 8));
            vec![x << a | y << b | z << c | w << d]
        };
        let halves = |x: Expr<f32>, y: Expr<f32>| {
            Self::half_code(x) << Self::place(0, 2, 16) | Self::half_code(y) << Self::place(1, 2, 16)
        };
        let bits = |value: Expr<f32>| value.bitcast::<u32>();
        let srgb = |value: Expr<f32>| Self::srgb_from_linear(value.clamp(0.0, 1.0));
        match format {
            TextureFormat::R8Unorm => vec![Self::unorm_code(x)],
            TextureFormat::RG8Unorm => {
                vec![Self::unorm_code(x) << Self::place(0, 2, 8) | Self::unorm_code(y) << Self::place(1, 2, 8)]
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
        let byte = |channel: u32| Self::unorm(words[0], Self::place(channel, 4, 8));
        let half = |i: usize, channel: u32| Self::half(words[i], Self::place(channel, 2, 16));
        let float = |i: usize| words[i].bitcast::<f32>();
        let srgb = |channel: u32| Self::linear(byte(channel));
        match format {
            TextureFormat::R8Unorm => float4(Self::unorm(words[0], 0), 0.0, 0.0, 1.0),
            TextureFormat::RG8Unorm => {
                let [x, y] = [0, 1].map(|channel| Self::unorm(words[0], Self::place(channel, 2, 8)));
                float4(x, y, 0.0, 1.0)
            }
            TextureFormat::RGBA8Unorm => float4(byte(0), byte(1), byte(2), byte(3)),
            TextureFormat::RGBA8UnormSRGB => float4(srgb(0), srgb(1), srgb(2), byte(3)),
            TextureFormat::BGRA8Unorm => float4(byte(2), byte(1), byte(0), byte(3)),
            TextureFormat::BGRA8UnormSRGB => float4(srgb(2), srgb(1), srgb(0), byte(3)),
            TextureFormat::R16Float => float4(Self::half(words[0], 0), 0.0, 0.0, 1.0),
            TextureFormat::RG16Float => float4(half(0, 0), half(0, 1), 0.0, 1.0),
            TextureFormat::RGBA16Float => float4(half(0, 0), half(0, 1), half(1, 0), half(1, 1)),
            TextureFormat::R32Float | TextureFormat::Depth32Float => float4(float(0), 0.0, 0.0, 1.0),
            TextureFormat::RG32Float => float4(float(0), float(1), 0.0, 1.0),
            TextureFormat::RGBA32Float => float4(float(0), float(1), float(2), float(3)),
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

    /// Writes the texel with a number, counted from the address of the first.
    /// The format is known while the kernel is built. Faster than
    /// [`encode`](Self::encode) with an address for each lane, which a
    /// processor computes with twice the bits.
    pub(crate) fn encode_at(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>, color: Value<Float4>) {
        Self::set_words(format, texels, index, &Self::pack(format, color));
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
    fn words_at(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>) -> Vec<Expr<u32>> {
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

    /// Reads the texel with a number, see [`encode_at`](Self::encode_at).
    pub(crate) fn decode_at(format: TextureFormat, texels: Expr<u64>, index: Expr<u32>) -> Value<Float4> {
        Self::unpack(format, &Self::words_at(format, texels, index))
    }

    /// Repeats the first texel of some memory as the one with a number somewhere else, see
    /// [`encode_at`](Self::encode_at).
    pub(crate) fn repeat_at(format: TextureFormat, texel: Expr<u64>, texels: Expr<u64>, index: Expr<u32>) {
        Self::set_words(format, texels, index, &Self::words_at(format, texel, 0u32.constant()));
    }

    /// Writes one texel of a format known while the kernel is built.
    pub fn encode(format: TextureFormat, address: Expr<u64>, color: Value<Float4>) {
        Self::encode_at(format, address, 0u32.constant(), color);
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

    /// The texel an index beyond the edge stands for.
    #[function]
    fn wrap(index: i32, size: i32, mode: u32) -> u32 {
        let clamped = index.clamp(0, size - 1);
        let period = (mode == AddressMode::Mirror as u32).select::<i32>(size * 2, size);
        let remainder = index % period;
        let positive = (remainder < 0).select::<i32>(remainder + period, remainder);
        let wrapped = (positive >= size).select::<i32>(period - 1 - positive, positive);
        (mode == AddressMode::Clamp as u32).select::<i32>(clamped, wrapped) as u32
    }

    /// The colour at `at` from one level.
    #[function]
    fn filter(
        descriptor: &[u32],
        sampler: &[u32],
        #[constant] volume: bool,
        #[constant] cube: bool,
        at: Float3,
        layer: u32,
        level: u32,
        linear: bool,
    ) -> Float4 {
        let width = (descriptor[2] >> level).max(1);
        let height = (descriptor[3] >> level).max(1);
        let depth = if volume { (descriptor[4] >> level).max(1) } else { 1u32.constant() };
        let shift = linear.select::<f32>(0.5, 0.0);
        // Far outside, the index would not fit; such coordinates are noise.
        let scaled = (at * float3(width as f32, height as f32, depth as f32) - shift).clamp(-1.0e9, 1.0e9);
        let corner = scaled.floor();
        let part = scaled - corner;
        let first = corner.cast::<i32>();
        let taps = linear.select::<u32>(if volume { 8u32.constant() } else { 4u32.constant() }, 1);
        // Three faces meet at the corner of a cube, where there is no fourth texel. The
        // others share its weight, which is their mean in its place.
        let (beyond_x, beyond_y) = (first.x + 1 >= width as i32, first.y + 1 >= height as i32);
        let outside_x = (first.x < 0).select::<f32>(1.0 - part.x, beyond_x.select::<f32>(part.x, 0.0));
        let outside_y = (first.y < 0).select::<f32>(1.0 - part.y, beyond_y.select::<f32>(part.y, 0.0));
        let share = linear.select::<f32>(outside_x * outside_y * (1.0 / 3.0), 0.0);
        let mut color = float4(0.0, 0.0, 0.0, 0.0);
        for tap in 0..taps {
            let (i, j, k) = (tap & 1, (tap >> 1) & 1, tap >> 2);
            let (column, row) = (first.x + i as i32, first.y + j as i32);
            let (x, y, z) = if cube {
                Texels::cube_texel(column, row, layer, width as i32)
            } else {
                let x = Texels::wrap(column, width as i32, sampler[3]);
                let y = Texels::wrap(row, height as i32, sampler[4]);
                let z = if volume { Texels::wrap(first.z + k as i32, depth as i32, sampler[5]) } else { layer };
                (x, y, z)
            };
            let mut weight = (i == 0).select::<f32>(1.0 - part.x, part.x);
            weight *= (j == 0).select::<f32>(1.0 - part.y, part.y);
            if volume {
                weight *= (k == 0).select::<f32>(1.0 - part.z, part.z);
            }
            if cube {
                let is_outside_x = column < 0 || column >= width as i32;
                let is_outside_y = row < 0 || row >= height as i32;
                weight = (is_outside_x & is_outside_y).select::<f32>(0.0, weight + share);
            }
            let weight = linear.select::<f32>(weight, 1.0);
            // Without a weight an infinite texel counts for nothing, too.
            let part = Texels::decode(descriptor, Texels::offset(descriptor, x, y, z, level)) * weight;
            color += (weight != 0.0).select::<Float4>(part, float4(0.0, 0.0, 0.0, 0.0));
        }
        color
    }

    /// The texel at a place of a face, or the one of the next face for places
    /// beyond the edge.
    #[function]
    fn cube_texel(x: i32, y: i32, face: u32, size: i32) -> (u32, u32, u32) {
        let mut texel = uint3(x as u32, y as u32, face);
        if x < 0 || y < 0 || x >= size || y >= size {
            let s = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let t = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let sign = (face % 2 == 1).select::<f32>(-1.0, 1.0);
            let along_x = float3(sign, -t, -s * sign);
            let along_y = float3(s, sign, t * sign);
            let along_z = float3(s * sign, -t, sign);
            let toward = (face < 2).select::<Float3>(along_x, (face < 4).select::<Float3>(along_y, along_z));
            let (place, next, _) = Texels::cube_face(toward);
            let place = (place * size as f32).cast::<i32>();
            texel = uint3(place.x.clamp(0, size - 1) as u32, place.y.clamp(0, size - 1) as u32, next);
        }
        (texel.x, texel.y, texel.z)
    }

    /// How a change `d` of a direction moves it along the two axes of the face
    /// that `v` goes through, and out of it.
    #[function]
    fn cube_axes(v: Float3, d: Float3) -> Float3 {
        let a = v.abs();
        let is_z = a.z >= a.x && a.z >= a.y;
        let is_y = !is_z & (a.y >= a.x);
        let along_z = (v.z < 0.0).select::<Float3>(float3(-d.x, -d.y, -d.z), float3(d.x, -d.y, d.z));
        let along_y = (v.y < 0.0).select::<Float3>(float3(d.x, -d.z, -d.y), float3(d.x, d.z, d.y));
        let along_x = (v.x < 0.0).select::<Float3>(float3(d.z, -d.y, -d.x), float3(-d.z, -d.y, d.x));
        is_z.select::<Float3>(along_z, is_y.select::<Float3>(along_y, along_x))
    }

    /// The face of a cube a direction goes through, where on it, and the size
    /// of the direction's largest component.
    #[function]
    fn cube_face(v: Float3) -> (Float2, u32, f32) {
        let a = v.abs();
        let is_z = a.z >= a.x && a.z >= a.y;
        let is_y = !is_z & (a.y >= a.x);
        let place = Texels::cube_axes(v, v);
        let (st, largest) = (place.xy, place.z);
        let main = is_z.select::<f32>(v.z, is_y.select::<f32>(v.y, v.x));
        let axis = is_z.select::<u32>(4, is_y.select::<u32>(2, 0));
        let face = axis + (main < 0.0).select::<u32>(1, 0);
        (st / largest * 0.5 + 0.5, face, largest)
    }

    pub(crate) fn sample(
        handle: Expr<u64>,
        sampler: Expr<u64>,
        shape: TextureShape,
        at: Value<Float3>,
        layer: Expr<u32>,
        level: Option<Expr<f32>>,
    ) -> Value<Float4> {
        let descriptor = Self::words(handle, Self::WORDS);
        let sampler = Self::words(sampler, Self::SAMPLER_WORDS);
        let size = Vector([2u32, 3, 4].map(|i| descriptor.at(i).get().cast::<f32>()));
        let (place, layer, largest) = if shape == TextureShape::Cube {
            let (st, face, largest) = Self::cube_face(at);
            (st.extend(0.0), face, Some(largest))
        } else {
            (at, layer, None)
        };
        let level = level.unwrap_or_else(|| {
            let extent = |d: Value<Float3>| {
                let texels = match (shape, largest) {
                    // Across the face, which spans two units. A change of the
                    // direction's length alone moves nothing.
                    (TextureShape::Cube, Some(largest)) => {
                        let (from, change) = (Self::cube_axes(at, at), Self::cube_axes(at, d));
                        let moved = change.xy() - from.xy() * (change.z() / largest);
                        (moved * (size.x() * 0.5 / largest)).extend(0.0)
                    }
                    (TextureShape::D3, _) => d * size,
                    _ => Vector([d.x() * size.x(), d.y() * size.y(), 0.0f32.into_value()]),
                };
                texels.dot(texels)
            };
            let (dx, dy) = (extent(at.map(Shader::ddx)), extent(at.map(Shader::ddy)));
            dx.max(dy).max(1.0e-20).log2() * 0.5
        });
        let (volume, cube) = (shape == TextureShape::D3, shape == TextureShape::Cube);
        Self::sample_levels(descriptor, sampler, volume, cube, place, layer, level)
    }

    #[function]
    fn sample_levels(
        descriptor: &[u32],
        sampler: &[u32],
        #[constant] volume: bool,
        #[constant] cube: bool,
        at: Float3,
        layer: u32,
        level: f32,
    ) -> Float4 {
        let last = (descriptor[5] - 1) as f32;
        let level = level.clamp(sampler[6].bitcast::<f32>(), sampler[7].bitcast::<f32>());
        let linear = (level <= 0.0).select::<u32>(sampler[1], sampler[0]) == 1;
        let between = sampler[2] == 1;
        let level = level.clamp(0.0, last);
        // (In the middle of two levels it is the one with the lower number, as Vulkan recommends.)
        let first = between.select::<f32>(level.floor(), (level - 0.5).ceil().max(0.0)).min(last);
        let part = level - first;
        let mut color = Texels::filter(descriptor, sampler, volume, cube, at, layer, first as u32, linear);
        if between && part > 0.0 {
            let next = Texels::filter(descriptor, sampler, volume, cube, at, layer, first as u32 + 1, linear);
            color = color.mix(next, part);
        }
        color
    }
}

// The names the kernel language's constructors have inside `#[function]`.
use crate::kernel::{float2, float3, float4, uint3};
