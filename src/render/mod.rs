//! Drawing triangles, with kernels: every device draws the same picture.
//!
//! A [`Renderer`] is made of two shaders. Its vertex shader gives each vertex a
//! position, and its fragment shader gives each pixel of a triangle a colour.
//! [`Renderer::draw`] draws triangles into a [`Target`], as a [`State`] says.

mod portable;
mod state;
mod target;
mod tile;
mod triangle;

pub use portable::Portable;
pub use state::{Blend, Cull, State, Winding};
pub use target::{Pixel, Target};
pub use tile::{Depths, Heap, Tile, Varying};
pub use triangle::{Corner, Triangle};

use crate::algorithm::Scan;
use crate::device::{BackendKind, Buffer, Device, Invocation, Resource};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::kernel::{Expr, Grid, KernelType, UInt2, Vector4};
use crate::support::Support;
use crate::system::Blocking;
use std::marker::PhantomData;
use std::ops::Range;

/// Names the kernel that runs a vertex shader: `S` is the types that it is made
/// for, and the shader.
struct Shade<S>(PhantomData<S>);

/// Names the kernel that draws tiles with a fragment shader, as [`Shade`].
struct Raster<S>(PhantomData<S>);

/// Makes the kernel of the vertices: the vertices, the bindings, the corners and
/// what the vertices carry, and the size of the picture.
type Shading<V, A, B> = Box<dyn Fn(&Buffer<V>, &B, &Buffer<Corner>, &Buffer<A>, UInt2) -> Invocation + Send + Sync>;

/// Makes the kernel of the tiles: the bins, the lists, the triangles, what the
/// vertices carry, the bindings, the target, the state, and the size of a tile.
type Rastering<A, B, P> = Box<dyn Fn(&Buffer<u32>, &Buffer<u32>, &Buffer<Triangle>, &Buffer<A>, &B, &Target<P>, &State, u32) -> Invocation + Send + Sync>;

/// Draws triangles with two shaders.
///
/// `V` is a vertex, `A` what a vertex carries on to the pixels of its triangles,
/// `B` the bindings (what both shaders are given besides: `()`,
/// [`crate::Uniform`], [`Image`], [`Buffer`], or a tuple of them), and `P` a pixel
/// of the pictures that are drawn into.
///
/// ```
/// use mibri::prelude::*;
/// use mibri::render::{Renderer, State, Target};
/// use mibri::Uniform;
///
/// /// The position of a vertex in clip space, and what it carries: its colour.
/// #[function]
/// fn vertex(vertex: Float4, scale: f32) -> (Float4, Float4) {
///     (Vector4::of(vertex.x * scale, vertex.y * scale, 0.5, 1.0), Vector4::of(vertex.z, vertex.w, 0.0, 1.0))
/// }
///
/// #[function]
/// fn fragment(color: Float4, scale: f32) -> Float4 {
///     color
/// }
///
/// let device = Device::new()?;
/// let target = Target::new(&Image::<Rgba8>::new(&device, 4, 4)?)?;
/// let mut renderer = Renderer::<Float4, Float4, Uniform<f32>, Rgba8>::new(&device, vertex, fragment)?;
/// // The lower left half of the picture, in red.
/// let corners = [Float4::new(-1.0, 1.0, 1.0, 0.0), Float4::new(-1.0, -1.0, 1.0, 0.0), Float4::new(1.0, -1.0, 1.0, 0.0)];
/// renderer.draw(&device.buffer_from(&corners)?, None, &Uniform(1.0), &target, &State::default())?;
/// let pixels = target.color().read()?;
/// assert_eq!(pixels[3 * 4], Rgba8::new(255, 0, 0, 255));
/// assert_eq!(pixels[3], Rgba8::new(0, 0, 0, 0));
/// # Ok::<(), mibri::Error>(())
/// ```
pub struct Renderer<V, A, B, P> {
    /// The pixels along a side of a tile. Each tile is drawn by one invocation, and
    /// has a list of the triangles that reach it. The size changes how long drawing
    /// takes, and nothing in the picture. At first it is 16 on processors, and 4 on
    /// GPUs, which are fast where many invocations do little each.
    pub tile: u32,
    /// The most entries that the lists of all tiles may grow to: at first they have
    /// [`Renderer::ENTRIES`]. Triangles that need more are drawn in several parts, one
    /// after the other.
    pub limit: usize,
    device: Device,
    shade: Shading<V, A, B>,
    raster: Rastering<A, B, P>,
    corners: Buffer<Corner>,
    varyings: Buffer<A>,
    triangles: Buffer<Triangle>,
    /// How many triangles reach each tile, and a zero behind them.
    counts: Buffer<u32>,
    /// Where the list of each tile ends, and how long all lists are.
    bins: Buffer<u32>,
    lists: Buffer<u32>,
}

impl<V, A, B, P> std::fmt::Debug for Renderer<V, A, B, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer").field("tile", &self.tile).field("limit", &self.limit).finish_non_exhaustive()
    }
}

impl<V: KernelType, A: KernelType, B: Resource + 'static, P: Pixel> Renderer<V, A, B, P> {
    /// The entries that the lists have room for at first. Triangles that cannot
    /// need more are drawn without asking the device how many they need.
    pub const ENTRIES: usize = 1 << 16;

    /// A renderer with the two shaders, which are functions, or closures that
    /// capture nothing.
    ///
    /// `vertex` takes a vertex and the bindings. It gives the position in clip
    /// space, and what the vertex carries. The position is x, y, z and w: x/w and
    /// y/w from -1 to 1 are the picture from the left to the right and from the
    /// bottom to the top, and z/w from 0 to 1 is the depth from the nearest to
    /// the farthest; what lies beyond is cut off.
    ///
    /// `fragment` takes what the vertices carry, at the place of a pixel
    /// ([`Varying::mix`], with weights that are right in perspective), and the
    /// bindings. It gives the colour: red, green, blue and how opaque it is.
    pub fn new<VS, FS>(device: &Device, vertex: VS, fragment: FS) -> Result<Self>
    where
        VS: Fn(V::Value, B::Read) -> (Vector4<Expr<f32>>, A::Value) + Copy + Send + Sync + 'static,
        FS: Fn(A::Value, B::Read) -> Vector4<Expr<f32>> + Copy + Send + Sync + 'static,
    {
        // A device keeps a kernel by the type of its shader: what a shader
        // captured, or a pointer to a function, would be mistaken for another.
        const { assert!(size_of::<VS>() + size_of::<FS>() == 0, "a shader is a function, or a closure that captures nothing") };
        let shade: Shading<V, A, B> = Box::new(move |vertices, bindings, corners, varyings, size| {
            let invocation = Invocation::new::<Shade<(V, A, B, VS)>>().read(vertices).shared(bindings);
            invocation.write(corners).write(varyings).value(size).body(move || {
                let (vertices, bindings) = (Support::view::<V>(), Support::shared::<B>());
                let (corners, varyings) = (Support::view_mut::<Corner>(), Support::view_mut::<A>());
                let size = Support::value::<UInt2>();
                let number = Grid::id().x;
                let (position, carried) = vertex(vertices.get(number), bindings);
                corners.set(number, Corner::new(position, size));
                varyings.set(number, carried);
            })
        });
        let raster: Rastering<A, B, P> = Box::new(move |bins, lists, triangles, varyings, bindings, target, state, tile| {
            let depth = target.depth();
            let blend = state.blend;
            let (test, write) = (depth.is_some() && state.depth_test, depth.is_some() && state.depth_write);
            let invocation = Invocation::new::<Raster<(A, B, P, FS)>>().constant(&blend).constant(&(depth.is_some(), test, write));
            let invocation = invocation.read(bins).read(lists).read(triangles).read(varyings).shared(bindings);
            let invocation = invocation.exclusive(target.color());
            let invocation = depth.iter().fold(invocation, |invocation, depth| invocation.exclusive(*depth));
            let depth = depth.is_some();
            invocation.value(tile).body(move || {
                let (bins, lists) = (Support::view::<u32>(), Support::view::<u32>());
                let (triangles, varyings) = (Support::view::<Triangle>(), Support::view::<A>());
                let bindings = Support::shared::<B>();
                let color = Support::exclusive::<Image<P>>();
                let depth = depth.then(Support::exclusive::<Image<f32>>);
                let tile = Support::value::<u32>();
                let fragment = move |carried| fragment(carried, bindings);
                Tile::draw(bins, lists, triangles, varyings, color, depth, tile, blend, test, write, fragment);
            })
        });
        Ok(Self {
            tile: if device.info().backend == BackendKind::CPU { 16 } else { 4 },
            limit: 1 << 24,
            device: device.clone(),
            shade,
            raster,
            corners: device.buffer(0)?,
            varyings: device.buffer(0)?,
            triangles: device.buffer(0)?,
            counts: device.buffer(0)?,
            bins: device.buffer(0)?,
            lists: device.buffer(Self::ENTRIES)?,
        })
    }

    /// Puts a buffer of at least `length` elements in the place of a shorter one.
    fn grow<T: KernelType>(buffer: &mut Buffer<T>, length: usize) -> Result<()> {
        if buffer.len() < length {
            // (Twice as many may be more than there is room for.)
            let device = buffer.device().clone();
            *buffer = device.buffer(length.max(2 * buffer.len())).or_else(|_| device.buffer(length))?;
        }
        Ok(())
    }

    /// Draws the triangles that each three of `indices` name, or each three of the
    /// vertices without indices, in their order: where triangles lie on top of
    /// each other, a later one is drawn over an earlier one.
    ///
    /// An index that names no vertex gives a triangle that is not drawn. The
    /// pictures of the target must not be among the bindings.
    pub fn draw(&mut self, vertices: &Buffer<V>, indices: Option<&Buffer<u32>>, bindings: &B, target: &Target<P>, state: &State) -> Result<()> {
        Blocking::wait(self.draw_async(vertices, indices, bindings, target, state))
    }

    /// As [`Renderer::draw`], for programs that cannot wait: see
    /// [`Buffer::read_async`]. (Only many triangles make the renderer ask the device
    /// for something. [`Renderer::draw`] draws the others everywhere.)
    pub async fn draw_async(&mut self, vertices: &Buffer<V>, indices: Option<&Buffer<u32>>, bindings: &B, target: &Target<P>, state: &State) -> Result<()> {
        let corners = indices.map_or(vertices.len(), Buffer::len);
        if corners % 3 != 0 {
            let what = if indices.is_some() { "indices" } else { "vertices" };
            return Err(Error::Invalid(format!("{corners} {what} are no triangles: each has three")));
        }
        if self.tile == 0 {
            return Err(Error::Invalid("a tile has at least one pixel".to_owned()));
        }
        let triangles = u32::try_from(corners / 3).map_err(|_| Error::Invalid(format!("kernels count no {corners} corners")))?;
        let [width, height] = target.color().size();
        if triangles == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        Self::grow(&mut self.corners, vertices.len())?;
        Self::grow(&mut self.varyings, vertices.len())?;
        let (corners, varyings) = (self.corners.slice(..vertices.len()), self.varyings.slice(..vertices.len()));
        let shade = (self.shade)(vertices, bindings, &corners, &varyings, UInt2::new(width, height));
        self.device.run(shade, vertices.count()?)?;
        self.pass(0..triangles, vertices.len(), indices, bindings, target, state).await
    }

    /// Draws the first half of a range of triangles, and then the second one.
    async fn halves(
        &mut self,
        range: Range<u32>,
        vertices: usize,
        indices: Option<&Buffer<u32>>,
        bindings: &B,
        target: &Target<P>,
        state: &State,
    ) -> Result<()> {
        let middle = range.start + (range.end - range.start) / 2;
        self.pass(range.start..middle, vertices, indices, bindings, target, state).await?;
        self.pass(middle..range.end, vertices, indices, bindings, target, state).await
    }

    /// Draws the triangles of a range, whose vertices were shaded.
    async fn pass(&mut self, range: Range<u32>, vertices: usize, indices: Option<&Buffer<u32>>, bindings: &B, target: &Target<P>, state: &State) -> Result<()> {
        let [width, height] = target.color().size();
        let (columns, rows) = (width.div_ceil(self.tile), height.div_ceil(self.tile));
        let blocks = columns.div_ceil(Tile::BLOCK) as usize * rows.div_ceil(Tile::BLOCK) as usize;
        let tiles = columns as usize * rows as usize + blocks;
        let count = range.end - range.start;
        // The entries of the lists if every triangle reaches as many tiles or blocks
        // as it can. Kernels count no more than 32 bits hold.
        let most = count as u64 * (Tile::FEW as u64).max(blocks as u64);
        if most > u32::MAX as u64 && count > 1 {
            return Box::pin(self.halves(range, vertices, indices, bindings, target, state)).await;
        }
        Self::grow(&mut self.triangles, count as usize)?;
        Self::grow(&mut self.counts, tiles + 1)?;
        Self::grow(&mut self.bins, tiles + 1)?;
        let (corners, varyings) = (self.corners.slice(..vertices), self.varyings.slice(..vertices));
        let triangles = self.triangles.slice(..count as usize);
        let (counts, bins) = (self.counts.slice(..=tiles), self.bins.slice(..=tiles));

        let faces = state.faces().map(u32::from);
        let (size, faces) = (UInt2::new(width, height), UInt2::new(faces[0], faces[1]));
        // (Without indices the kernel reads none: any buffer stands in for them.)
        let indexed = indices.unwrap_or(&self.lists);
        self.device.run(Triangle::setup(indexed, &corners, &triangles, range.start, size, faces, indices.is_some()), count)?;
        let tiled = UInt2::new(columns, rows);
        counts.fill(0)?;
        self.device.run(Triangle::bin(&triangles, &counts, &self.lists, self.tile, tiled, false), count)?;
        Scan::exclusive(&counts, &bins)?;

        // Reading waits for the device, so it is left out where the lists have
        // room in any case.
        if most > self.lists.len() as u64 {
            let entries = bins.slice(tiles..).read_async().await?[0] as usize;
            if entries > self.limit && count > 1 {
                return Box::pin(self.halves(range, vertices, indices, bindings, target, state)).await;
            }
            Self::grow(&mut self.lists, entries)?;
        }
        self.device.run(Triangle::bin(&triangles, &bins, &self.lists, self.tile, tiled, true), count)?;
        self.device.run(Tile::sort(&bins, &self.lists), bins.count()? - 1)?;
        let raster = (self.raster)(&bins.slice(..tiles), &self.lists, &triangles, &varyings, bindings, target, state, self.tile);
        self.device.run(raster, [columns, rows])
    }
}
