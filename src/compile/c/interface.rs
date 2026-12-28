//! Signatures of kernels and shaders, and what goes between these.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn hip_kernel(&mut self) {
        let size = self.kernel.argument_size;
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("struct alignas(16) MibriArguments {{ uchar bytes[{size}]; }};"));
        self.open(format!(
            "extern \"C\" __global__ __launch_bounds__({invocations}) void {}(MibriArguments args) {{",
            Self::ENTRY
        ));
        self.declarations();
        self.body();
        self.close("}");
    }

    /// The arguments, and where textures and samplers are found by number.
    const METAL_BUFFERS: &'static str = "constant uchar* args [[buffer(0)]], \
        constant MibriTexture* textures [[buffer(1)]], constant MibriSampler* samplers [[buffer(2)]]";

    pub(super) fn metal_kernel(&mut self) {
        let tables = Self::METAL_BUFFERS;
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("[[max_total_threads_per_threadgroup({invocations})]]"));
        self.open(format!(
            "kernel void {}({tables}, uint3 local_id [[thread_position_in_threadgroup]], \
             uint3 group_id [[threadgroup_position_in_grid]], uint3 group_count [[threadgroups_per_grid]], \
             uint lane [[thread_index_in_simdgroup]], uint subgroup_size [[threads_per_simdgroup]], \
             uint subgroup_id [[simdgroup_index_in_threadgroup]], \
             uint subgroup_count [[simdgroups_per_threadgroup]]) {{",
            Self::ENTRY
        ));
        self.declarations();
        self.body();
        self.close("}");
    }

    /// The structure that goes from the vertex to the fragment shader: four
    /// numbers at a time, floats apart from the rest.
    fn metal_varyings(&mut self) {
        let floats = self.kernel.interface.varyings.iter().filter(|(_, v)| v.scalar.is_float()).count();
        let others = self.kernel.interface.varyings.len() - floats;
        self.open("struct MibriVaryings {");
        self.line("float4 position [[position, invariant]];");
        for i in 0..floats.div_ceil(4) {
            self.line(format!("float4 f{i} [[user(f{i})]];"));
        }
        for i in 0..others.div_ceil(4) {
            self.line(format!("uint4 u{i} [[user(u{i}), flat]];"));
        }
        self.close("};");
    }

    /// Each varying's variable, its type and its place in `MibriVaryings`.
    fn metal_varying_places(&self) -> Vec<(LocalID, Scalar, String)> {
        let (mut floats, mut others) = (0, 0);
        let varyings = self.kernel.interface.varyings.iter();
        varyings
            .map(|(id, varying)| {
                let (letter, count) = if varying.scalar.is_float() { ("f", &mut floats) } else { ("u", &mut others) };
                let place = format!("{letter}{}[{}]", *count / 4, *count % 4);
                *count += 1;
                (*id, varying.scalar, place)
            })
            .collect()
    }

    pub(super) fn metal_vertex(&mut self) {
        let tables = Self::METAL_BUFFERS;
        self.metal_varyings();
        self.open(format!(
            "vertex MibriVaryings mibri_vertex({tables}, \
             uint vertex_index [[vertex_id]], uint instance_index [[instance_id]]) {{"
        ));
        self.declarations();
        self.body();
        self.line("MibriVaryings out = {};");
        if let Some(position) = self.kernel.interface.position {
            let [x, y, z, w] = position.map(|id| format!("l{}", id.0));
            self.line(format!("out.position = float4({x}, {y}, {z}, {w});"));
        }
        for (id, scalar, place) in self.metal_varying_places() {
            let value = format!("l{}", id.0);
            let value = if scalar.is_float() { value } else { self.bitcast(Scalar::U32, &value) };
            self.line(format!("out.{place} = {value};"));
        }
        self.line("return out;");
        self.close("}");
    }

    pub(super) fn metal_fragment(&mut self) {
        let tables = Self::METAL_BUFFERS;
        self.metal_varyings();
        let interface = &self.kernel.interface;
        let (colors, depth) = (interface.colors.clone(), interface.depth);
        self.open("struct MibriColors {");
        for i in 0..colors.len() {
            self.line(format!("float4 c{i} [[color({i})]];"));
        }
        if depth.is_some() {
            self.line("float depth [[depth(any)]];");
        }
        self.close("};");
        let result = if colors.is_empty() && depth.is_none() { "void" } else { "MibriColors" };
        self.open(format!(
            "fragment {result} mibri_fragment(MibriVaryings in [[stage_in]], \
             {tables}, bool front [[front_facing]]) {{"
        ));
        self.declarations();
        for (id, scalar, place) in self.metal_varying_places() {
            let value = format!("in.{place}");
            let value = if scalar.is_float() { value } else { self.bitcast(scalar, &value) };
            self.line(format!("l{} = {value};", id.0));
        }
        if let Some(position) = self.kernel.interface.fragment_position {
            for (id, component) in position.iter().zip(["x", "y", "z", "w"]) {
                self.line(format!("l{} = in.position.{component};", id.0));
            }
        }
        if let Some(id) = self.kernel.interface.front_facing {
            self.line(format!("l{} = front;", id.0));
        }
        self.body();
        if result != "void" {
            self.line("MibriColors out;");
            for (i, color) in colors.iter().enumerate() {
                let [r, g, b, a] = color.map(|id| format!("l{}", id.0));
                self.line(format!("out.c{i} = float4({r}, {g}, {b}, {a});"));
            }
            if let Some(id) = depth {
                self.line(format!("out.depth = l{};", id.0));
            }
            self.line("return out;");
        }
        self.close("}");
        self.out.push('\n');
    }
}
