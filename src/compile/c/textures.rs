//! Textures and samplers.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn texture(&mut self, ids: &[ValueID; 4], op: &TextureOp) {
        let (kind, expression) = match op {
            TextureOp::Sample { texture, sampler, shape, at, layer, level } => {
                let texture = self.sampled_texture(*shape, *texture);
                let sampler = format!("mibri_find<MibriSampler>(samplers, {}).sampler", self.value(*sampler));
                let [x, y, z] = at.map(|v| self.value(v));
                let place = match shape.coordinates() {
                    2 => format!("float2({x}, {y})"),
                    _ => format!("float3({x}, {y}, {z})"),
                };
                let layer = if shape.is_array() { format!(", {}", self.value(*layer)) } else { String::new() };
                let level = match level {
                    LevelOfDetail::Automatic => String::new(),
                    LevelOfDetail::Level(level) => format!(", level({})", self.value(*level)),
                };
                ("float4", format!("{texture}.sample({sampler}, {place}{layer}{level})"))
            }
            TextureOp::Load { texture, shape, at, level } => {
                let texture = self.sampled_texture(*shape, *texture);
                let [x, y, z] = at.map(|v| self.value(v));
                let place = match shape {
                    TextureShape::D2 => format!("uint2({x}, {y})"),
                    TextureShape::D2Array | TextureShape::Cube => format!("uint2({x}, {y}), {z}"),
                    TextureShape::D3 => format!("uint3({x}, {y}, {z})"),
                };
                ("float4", format!("{texture}.read({place}, {})", self.value(*level)))
            }
            TextureOp::Size { texture, shape } => {
                let t = self.sampled_texture(*shape, *texture);
                let depth = match shape {
                    TextureShape::D2 => "1u".to_owned(),
                    TextureShape::D2Array => format!("{t}.get_array_size()"),
                    TextureShape::D3 => format!("{t}.get_depth()"),
                    TextureShape::Cube => "6u".to_owned(),
                };
                ("uint4", format!("uint4({t}.get_width(), {t}.get_height(), {depth}, {t}.get_num_mip_levels())"))
            }
            TextureOp::LoadStorage { texture, at } => {
                let [x, y] = at.map(|v| self.value(v));
                ("float4", format!("{}.read(uint2({x}, {y}))", self.storage_texture(*texture)))
            }
            TextureOp::StorageSize { texture } => {
                let t = self.storage_texture(*texture);
                ("uint4", format!("uint4({t}.get_width(), {t}.get_height(), 1u, 1u)"))
            }
        };
        let result = format!("r{}", ids[0].0);
        self.line(format!("const {kind} {result} = {expression};"));
        for (id, component) in ids.iter().zip(["x", "y", "z", "w"]) {
            let name = self.type_name(self.kernel.scalar(*id));
            self.line(format!("const {name} v{} = {result}.{component};", id.0));
        }
    }

    pub(super) fn store_texture(&mut self, texture: ValueID, at: &[ValueID; 2], value: &[ValueID; 4]) {
        let texture = self.storage_texture(texture);
        let [x, y] = at.map(|v| self.value(v));
        let [r, g, b, a] = value.map(|v| self.value(v));
        self.line(format!("{texture}.write(float4({r}, {g}, {b}, {a}), uint2({x}, {y}));"));
    }

    fn sampled_texture(&self, shape: TextureShape, texture: ValueID) -> String {
        let name = match shape {
            TextureShape::D2 => "MibriTexture2D",
            TextureShape::D2Array => "MibriTexture2DArray",
            TextureShape::D3 => "MibriTexture3D",
            TextureShape::Cube => "MibriTextureCube",
        };
        format!("mibri_find<{name}>(textures, {}).texture", self.value(texture))
    }

    fn storage_texture(&self, texture: ValueID) -> String {
        format!("mibri_find<MibriStorage>(textures, {}).texture", self.value(texture))
    }
}
