//! The targets of a pass once they are checked.

use super::{ColorTarget, DrawState, Load, Store, Targets};
use crate::backend::{ColorAttachment, PipelineState};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::texture::{Texture, TextureDescriptor, TextureMemory};

/// What a pass draws to, as commands hold it.
#[derive(Debug)]
pub struct Attachments {
    /// Width and height of all of them.
    pub size: [u32; 2],
    /// Samples per pixel of all of them.
    pub samples: u32,
    pub colors: Vec<ColorAttachment>,
    pub depth: Option<(TextureMemory, Load<f32>)>,
    pub depth_store: Store,
}

impl Attachments {
    const MAX_COLORS: usize = 4;

    pub fn new(device: &Device, targets: &Targets<'_>) -> Result<Self> {
        if targets.misplaced {
            return Err(Self::refused("`resolve` belongs to the colour target before it, but there is none"));
        }
        let mut shape = None;
        for target in &targets.colors {
            Self::check(target.texture, target.level, target.layer, &mut shape)?;
            if target.texture.descriptor().format.is_depth() {
                return Err(Self::refused("a depth texture cannot take colours"));
            }
            if let Some(resolve) = target.resolve {
                Self::check_resolve(device, target.texture.descriptor(), resolve.descriptor())?;
            }
        }
        Self::check_distinct(&targets.colors)?;
        if let Some((texture, load)) = targets.depth {
            if let Load::Clear(depth) = load
                && !(0.0..=1.0).contains(&depth)
            {
                return Err(Self::refused("depth is cleared to a value from 0 to 1"));
            }
            Self::check(texture, 0, 0, &mut shape)?;
            if !texture.descriptor().format.is_depth() {
                return Err(Self::refused("the depth target has no depth format"));
            }
        }
        if targets.colors.len() > Self::MAX_COLORS {
            return Err(Self::refused("at most four colour targets"));
        }
        let Some((size, samples)) = shape else { return Err(Self::refused("no targets")) };
        let attachment = |target: &ColorTarget<'_>| ColorAttachment {
            texture: target.texture.memory.clone(),
            level: target.level,
            layer: target.layer,
            load: target.load,
            resolve: target.resolve.map(|texture| texture.memory.clone()),
            store: target.store,
        };
        Ok(Self {
            size,
            samples,
            colors: targets.colors.iter().map(attachment).collect(),
            depth: targets.depth.map(|(texture, load)| (texture.memory.clone(), load)),
            depth_store: targets.depth_store,
        })
    }

    fn refused(message: &str) -> Error {
        Error::Invalid(format!("render pass: {message}"))
    }

    /// Checks one target. `shape` is the size and the number of samples that all have in common.
    fn check(texture: &Texture, level: u32, layer: u32, shape: &mut Option<([u32; 2], u32)>) -> Result<()> {
        let descriptor = texture.descriptor();
        if !descriptor.usage.target {
            return Err(Self::refused("a target needs `TextureDescriptor::target`"));
        }
        if level >= descriptor.levels || layer >= descriptor.depth {
            return Err(Self::refused("a target has no such level or layer"));
        }
        let [width, height, _] = descriptor.extent(level);
        let (size, samples) = *shape.get_or_insert(([width, height], descriptor.samples));
        if size != [width, height] {
            return Err(Self::refused("the targets have different sizes"));
        }
        if samples != descriptor.samples {
            return Err(Self::refused("the targets have different numbers of samples"));
        }
        Ok(())
    }

    fn check_resolve(device: &Device, from: &TextureDescriptor, to: &TextureDescriptor) -> Result<()> {
        if from.samples == 1 || to.samples != 1 || to.format != from.format || !to.usage.target {
            return Err(Self::refused("samples are resolved into a target of the same format with one sample"));
        }
        if [to.width, to.height] != [from.width, from.height] {
            return Err(Self::refused("samples are resolved into a target of the same size"));
        }
        if from.format.is_float32() && !device.info().float32_filter {
            return Err(Self::refused("the device cannot resolve samples of 32-bit floats"));
        }
        Ok(())
    }

    /// Checks that no level and layer is drawn to, or resolved into, twice.
    fn check_distinct(colors: &[ColorTarget<'_>]) -> Result<()> {
        let drawn = colors.iter().map(|target| (target.texture, target.level, target.layer));
        let resolved = colors.iter().filter_map(|target| target.resolve).map(|texture| (texture, 0, 0));
        let parts: Vec<_> = drawn.chain(resolved).collect();
        let is_repeated = |(i, (texture, level, layer)): (usize, &(&Texture, u32, u32))| {
            parts[..i].iter().any(|other| texture.memory.is(&other.0.memory) && (*level, *layer) == (other.1, other.2))
        };
        if parts.iter().enumerate().any(is_repeated) {
            return Err(Self::refused("a level of a texture can only be one target"));
        }
        Ok(())
    }

    /// What pipelines for draws to these targets are compiled for.
    pub fn pipeline_state(&self, draw: DrawState) -> PipelineState {
        PipelineState {
            colors: self.colors.iter().map(|color| color.texture.descriptor.format).collect(),
            depth: self.depth.as_ref().map(|(texture, _)| texture.descriptor.format),
            samples: self.samples,
            draw,
        }
    }

    /// All textures, also those that samples are resolved into.
    pub fn textures(&self) -> impl Iterator<Item = &TextureMemory> {
        let colors = self.colors.iter().flat_map(|color| std::iter::once(&color.texture).chain(&color.resolve));
        colors.chain(self.depth.as_ref().map(|(texture, _)| texture))
    }
}
