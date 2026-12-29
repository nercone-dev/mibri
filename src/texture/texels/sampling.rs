//! What a sampler does: addressing, filtering and mip levels.

use super::Texels;
use crate::ir::TextureShape;
use crate::kernel::{
    Expr, Float2, Float3, Float4, Int3, IntoValue, KernelType, Shader, Value, Variable, Vector, float3, float4, uint3,
};
use crate::support::Cast;
use crate::texture::{AddressMode, Filter, SamplerDescriptor};
use mibri_macros::function;

impl Cast<u32> for AddressMode {
    type Output = u32;

    fn cast_to(self) -> u32 {
        self as u32
    }
}

/// The words of a sampler.
impl Texels {
    // Filters are 1 if they are linear.
    const MINIFY: u32 = 0;
    const MAGNIFY: u32 = 1;
    const MIPMAP: u32 = 2;
    /// An [`AddressMode`] for each of three axes.
    const ADDRESS: u32 = 3;
    // Two `f32`.
    const LOWEST_LEVEL: u32 = 6;
    const HIGHEST_LEVEL: u32 = 7;
    const SAMPLER_WORDS: u32 = 8;

    pub fn sampler_descriptor(sampler: &SamplerDescriptor) -> [u32; Self::SAMPLER_WORDS as usize] {
        let filter = |filter: Filter| (filter == Filter::Linear) as u32;
        let [x, y, z] = sampler.address.map(|mode| mode as u32);
        let (lowest, highest) = sampler.levels;
        [
            filter(sampler.minify),
            filter(sampler.magnify),
            filter(sampler.mipmap),
            x,
            y,
            z,
            lowest.to_bits(),
            highest.to_bits(),
        ]
    }
}

impl Texels {
    /// The colour at a place from 0 to 1, or in a direction for a cube. Without a `level` it is the
    /// one that the change between neighbouring pixels asks for.
    pub fn sample(
        handle: Expr<u64>,
        sampler: Expr<u64>,
        shape: TextureShape,
        at: Value<Float3>,
        layer: Expr<u32>,
        level: Option<Expr<f32>>,
    ) -> Value<Float4> {
        let descriptor = Self::words(handle, Self::WORDS);
        let sampler = Self::words(sampler, Self::SAMPLER_WORDS);
        let size = Vector([Self::WIDTH, Self::HEIGHT, Self::DEPTH].map(|word| descriptor.at(word).get().cast::<f32>()));
        let (place, layer, largest) = if shape == TextureShape::Cube {
            let (place, face, largest) = Self::cube_face(at);
            (place.extend(0.0), face, Some(largest))
        } else {
            (at, layer, None)
        };
        let level = level.unwrap_or_else(|| Self::level_by_change(shape, size, at, largest));
        Self::sample_levels(descriptor, sampler, shape, place, layer, level)
    }

    /// The level whose texels are about as large as pixels. `size` is that of the first level, and
    /// `largest` the largest component of a direction.
    fn level_by_change(
        shape: TextureShape,
        size: Value<Float3>,
        at: Value<Float3>,
        largest: Option<Expr<f32>>,
    ) -> Expr<f32> {
        // The square of the texels between two neighbours.
        let distance = |change: Value<Float3>| {
            let texels = match (shape, largest) {
                // Across the face, which spans two units. A change of the
                // direction's length alone moves nothing.
                (TextureShape::Cube, Some(largest)) => {
                    let (from, change) = (Self::cube_axes(at, at), Self::cube_axes(at, change));
                    let moved = change.xy() - from.xy() * (change.z() / largest);
                    (moved * (size.x() * 0.5 / largest)).extend(0.0)
                }
                (TextureShape::D3, _) => change * size,
                _ => Vector([change.x() * size.x(), change.y() * size.y(), 0.0f32.into_value()]),
            };
            texels.dot(texels)
        };
        let (x, y) = (distance(at.map(Shader::ddx)), distance(at.map(Shader::ddy)));
        x.max(y).max(1.0e-20).log2() * 0.5
    }

    /// The colour at a place from the levels around `level`.
    #[function]
    fn sample_levels(
        descriptor: &[u32],
        sampler: &[u32],
        #[constant] shape: TextureShape,
        at: Float3,
        layer: u32,
        level: f32,
    ) -> Float4 {
        let last = (descriptor[Texels::LEVELS] - 1) as f32;
        let level = level
            .clamp(sampler[Texels::LOWEST_LEVEL].bitcast::<f32>(), sampler[Texels::HIGHEST_LEVEL].bitcast::<f32>());
        let linear = (level <= 0.0).select::<u32>(sampler[Texels::MAGNIFY], sampler[Texels::MINIFY]) == 1;
        let between = sampler[Texels::MIPMAP] == 1;
        let level = level.clamp(0.0, last);
        // (In the middle of two levels it is the one with the lower number, as Vulkan recommends.)
        let first = between.select::<f32>(level.floor(), (level - 0.5).ceil().max(0.0)).min(last);
        let part = level - first;
        let mut color = Texels::filter(descriptor, sampler, shape, at, layer, first as u32, linear);
        if between && part > 0.0 {
            let next = Texels::filter(descriptor, sampler, shape, at, layer, first as u32 + 1, linear);
            color = color.mix(next, part);
        }
        color
    }

    /// The colour at `at` from one level.
    #[function]
    fn filter(
        descriptor: &[u32],
        sampler: &[u32],
        #[constant] shape: TextureShape,
        at: Float3,
        layer: u32,
        level: u32,
        linear: bool,
    ) -> Float4 {
        let (volume, cube) = host!((shape == TextureShape::D3, shape == TextureShape::Cube));
        let width = Texels::extent(descriptor, Texels::WIDTH, level);
        let height = Texels::extent(descriptor, Texels::HEIGHT, level);
        let depth = if volume { Texels::extent(descriptor, Texels::DEPTH, level) } else { 1u32.constant() };
        let shift = linear.select::<f32>(0.5, 0.0);
        // Far outside, the index would not fit; such coordinates are noise.
        let scaled = (at * float3(width as f32, height as f32, depth as f32) - shift).clamp(-1.0e9, 1.0e9);
        let corner = scaled.floor();
        let part = scaled - corner;
        let first = corner.cast::<i32>();
        let taps = linear.select::<u32>(if volume { 8u32.constant() } else { 4u32.constant() }, 1);
        let share = linear.select::<f32>(Texels::cube_corner(first, part, width, height) * (1.0 / 3.0), 0.0);
        let mut color = float4(0.0, 0.0, 0.0, 0.0);
        for tap in 0..taps {
            let (i, j, k) = (tap & 1, (tap >> 1) & 1, tap >> 2);
            let (column, row) = (first.x + i as i32, first.y + j as i32);
            let (x, y, z) = if cube {
                Texels::cube_texel(column, row, layer, width as i32)
            } else {
                let x = Texels::wrap(column, width as i32, sampler[Texels::ADDRESS]);
                let y = Texels::wrap(row, height as i32, sampler[Texels::ADDRESS + 1]);
                let z = if volume {
                    Texels::wrap(first.z + k as i32, depth as i32, sampler[Texels::ADDRESS + 2])
                } else {
                    layer
                };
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
            // An infinite texel without a weight counts for nothing, too.
            let part = Texels::decode_any(descriptor, Texels::offset(descriptor, x, y, z, level)) * weight;
            color += (weight != 0.0).select::<Float4>(part, float4(0.0, 0.0, 0.0, 0.0));
        }
        color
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

    /// The weight of the texel that is missing where three faces of a cube meet, and zero elsewhere.
    /// The three others share it, which is their mean in its place, as Vulkan recommends.
    #[function]
    fn cube_corner(first: Int3, part: Float3, width: u32, height: u32) -> f32 {
        let (beyond_x, beyond_y) = (first.x + 1 >= width as i32, first.y + 1 >= height as i32);
        let outside_x = (first.x < 0).select::<f32>(1.0 - part.x, beyond_x.select::<f32>(part.x, 0.0));
        let outside_y = (first.y < 0).select::<f32>(1.0 - part.y, beyond_y.select::<f32>(part.y, 0.0));
        outside_x * outside_y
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
}
