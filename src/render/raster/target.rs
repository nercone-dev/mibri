//! The targets of a pass as memory, and what happens to them before and after the draws.

use crate::backend::{Allocation, Resource};
use crate::commands::Commands;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::invocation::Invocation;
use crate::ir::{Access, Stage};
use crate::kernel::{Argument, Float4, Global, KernelType, Value, Vector};
use crate::texture::{Texels, TextureDescriptor, TextureMemory, TextureStorage};
use mibri_macros::function;
use std::sync::Arc;

/// Where a target's texels are, and how many a row has.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct Target {
    pub(super) address: u64,
    width: u32,
    padding: u32,
}

impl Target {
    /// The number of a sample among those of the target.
    #[function]
    pub(super) fn index(target: Target, #[constant] samples: u32, x: u32, y: u32, sample: u32) -> u32 {
        (y * target.width + x) * samples + sample
    }
}

/// A level and layer of a texture that kernels draw to.
pub(super) struct TargetMemory {
    target: Target,
    texels: Arc<dyn Allocation>,
}

impl TargetMemory {
    /// Texels in a workgroup that repeats one: whole rows of vectors.
    const REPEATED: u32 = 256;

    pub(super) fn new(texture: &TextureMemory, level: u32, layer: u32) -> Result<Self> {
        let TextureStorage::Memory { texels, .. } = &texture.storage else {
            return Err(Error::Invalid("a texture of a device with rendering hardware".to_owned()));
        };
        let descriptor = &texture.descriptor;
        let [width, _, layers] = descriptor.extent(level);
        let before = descriptor.level_size(level) / layers as u64 * layer as u64;
        let offset = Texels::level_offset(descriptor, level) + before;
        let target = Target { address: texels.address() + offset, width, padding: 0 };
        Ok(Self { target, texels: texels.clone() })
    }

    /// The next argument of a kernel, for a parameter of the type [`Target`].
    pub(super) fn bind(&self, kernel: &mut Invocation, access: Access) {
        kernel.data(&self.target);
        kernel.resources.push((Resource::Memory { memory: self.texels.clone(), range: None }, access));
    }

    /// Fills a level and layer with a colour.
    pub(super) fn clear(
        commands: &mut Commands,
        texture: &TextureMemory,
        level: u32,
        layer: u32,
        color: [f32; 4],
    ) -> Result<()> {
        let target = Self::new(texture, level, layer)?;
        let TextureDescriptor { format, samples, .. } = texture.descriptor;
        let [width, height, _] = texture.descriptor.extent(level);
        // All samples are the same, so they count as pixels of a wider row.
        let size = [width * samples, height];
        let index = move |target: &Value<Target>| Global::id().y() * (target.width * samples) + Global::id().x();
        // To encode each texel anew takes a processor many times as long as to write them, and a GPU
        // less than to start another kernel.
        if commands.device().info().backend != BackendKind::CPU {
            let mut kernel = Invocation::new(Stage::Compute, "clear", concat!(module_path!(), "::clear"));
            kernel.constant(&(format, samples));
            target.bind(&mut kernel, Access::ReadWrite);
            kernel.data(&Vector(color));
            kernel.body(move || {
                let (target, color) = (Target::parameter(), Float4::parameter());
                Texels::encode_at(format, target.address, index(&target), color);
            });
            commands.dispatch(kernel, size)?;
            return Ok(());
        }

        let texels = commands.device().scratch(size_of::<Float4>() as u64)?;
        let texel = Self { target: Target { address: texels.address(), width: 1, padding: 0 }, texels };
        let mut kernel = Invocation::new(Stage::Compute, "encode", concat!(module_path!(), "::encode"));
        kernel.workgroup(1);
        kernel.constant(&format);
        texel.bind(&mut kernel, Access::ReadWrite);
        kernel.data(&Vector(color));
        kernel.body(move || {
            let (texel, color) = (Target::parameter(), Float4::parameter());
            Texels::encode(format, texel.address, color);
        });
        commands.dispatch(kernel, 1)?;

        let mut kernel = Invocation::new(Stage::Compute, "repeat", concat!(module_path!(), "::repeat"));
        kernel.workgroup(Self::REPEATED);
        kernel.constant(&(format, samples));
        target.bind(&mut kernel, Access::ReadWrite);
        texel.bind(&mut kernel, Access::Read);
        kernel.body(move || {
            let (target, texel) = (Target::parameter(), Target::parameter());
            Texels::repeat_at(format, texel.address, target.address, index(&target));
        });
        commands.dispatch(kernel, size)?;
        Ok(())
    }

    /// Writes the average of each pixel's samples to the first level of a texture.
    pub(super) fn resolve(&self, commands: &mut Commands, samples: u32, to: &TextureMemory) -> Result<()> {
        let format = to.descriptor.format;
        let [width, height, _] = to.descriptor.extent(0);
        let mut kernel = Invocation::new(Stage::Compute, "resolve", concat!(module_path!(), "::resolve"));
        kernel.workgroup([8, 8]);
        kernel.constant(&(format, samples));
        self.bind(&mut kernel, Access::ReadWrite);
        Self::new(to, 0, 0)?.bind(&mut kernel, Access::ReadWrite);
        kernel.body(move || {
            let (from, to) = (Target::parameter(), Target::parameter());
            let id = Global::id();
            let mut sum = Float4::splat(0.0).constant();
            for sample in 0..samples {
                let index = Target::index(from, samples, id.x(), id.y(), sample);
                sum = sum + Texels::decode_at(format, from.address, index);
            }
            let index = Target::index(to, 1, id.x(), id.y(), 0);
            Texels::encode_at(format, to.address, index, sum * (1.0 / samples as f32));
        });
        commands.dispatch(kernel, [width, height])?;
        Ok(())
    }
}
