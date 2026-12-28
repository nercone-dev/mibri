//! What a pass draws to.

use crate::texture::Texture;

/// What a target holds when a pass starts.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Load<T> {
    /// This colour or depth in every pixel.
    Clear(T),
    /// What it held before.
    Keep,
}

/// What becomes of a target after a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Store {
    /// It holds what was drawn.
    #[default]
    Keep,
    /// Nobody needs it any more, and what it holds is undefined. GPUs that draw in tiles, as those of
    /// Apple and of phones do, then never write it to memory.
    Discard,
}

/// A level and layer of a texture that a pass draws to.
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget<'a> {
    /// The texture.
    pub texture: &'a Texture,
    /// The mip level.
    pub level: u32,
    /// The layer, or the side of a cube.
    pub layer: u32,
    /// What it holds when the pass starts.
    pub load: Load<[f32; 4]>,
    /// Gets the average of each pixel's samples after the pass.
    pub resolve: Option<&'a Texture>,
    /// What becomes of the texture itself after the pass.
    pub store: Store,
}

impl<'a> ColorTarget<'a> {
    /// The first level and layer of a texture.
    pub const fn new(texture: &'a Texture, load: Load<[f32; 4]>) -> Self {
        Self { texture, level: 0, layer: 0, load, resolve: None, store: Store::Keep }
    }

    /// Another mip level.
    pub const fn level(self, level: u32) -> Self {
        Self { level, ..self }
    }

    /// Another layer, or side of a cube.
    pub const fn layer(self, layer: u32) -> Self {
        Self { layer, ..self }
    }

    /// Averages the samples of each pixel into `texture` after the pass.
    pub const fn resolve(self, texture: &'a Texture) -> Self {
        Self { resolve: Some(texture), ..self }
    }

    /// Says that nobody needs the texture itself after the pass, as when its samples were
    /// averaged into another one.
    pub const fn discard(self) -> Self {
        Self { store: Store::Discard, ..self }
    }
}

/// What a pass draws to.
#[derive(Clone, Default, Debug)]
pub struct Targets<'a> {
    pub(super) colors: Vec<ColorTarget<'a>>,
    pub(super) depth: Option<(&'a Texture, Load<f32>)>,
    pub(super) depth_store: Store,
    /// `resolve` was called before there was a colour target.
    pub(super) misplaced: bool,
}

impl<'a> Targets<'a> {
    /// One texture.
    pub fn new(texture: &'a Texture, load: Load<[f32; 4]>) -> Self {
        Self::default().color(ColorTarget::new(texture, load))
    }

    /// Adds a target for the next colour the fragment shader gives.
    pub fn color(mut self, target: ColorTarget<'a>) -> Self {
        self.colors.push(target);
        self
    }

    /// Sets the texture that holds the depth of each pixel.
    pub fn depth(mut self, texture: &'a Texture, load: Load<f32>) -> Self {
        self.depth = Some((texture, load));
        self
    }

    /// Says that nobody needs the depths after the pass, which is so for most.
    pub fn discard_depth(mut self) -> Self {
        self.depth_store = Store::Discard;
        self
    }

    /// Averages the samples of the last colour target into `texture`.
    pub fn resolve(mut self, texture: &'a Texture) -> Self {
        match self.colors.last_mut() {
            Some(target) => target.resolve = Some(texture),
            None => self.misplaced = true,
        }
        self
    }

    pub(crate) fn textures(&self) -> impl Iterator<Item = &'a Texture> + '_ {
        let colors = self.colors.iter().flat_map(|c| std::iter::once(c.texture).chain(c.resolve));
        colors.chain(self.depth.map(|(texture, _)| texture))
    }
}
