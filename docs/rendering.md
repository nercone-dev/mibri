# Rendering

Shaders are written like [kernels](kernels.md). A vertex shader gives a position in
clip space, and may give a value for the fragment shader as well. A fragment shader
gives a colour, or a tuple of up to four, one for each target. For a pass that only has a depth, as for
shadows, it has no result: `#[fragment] fn shadow() {}`.

```rust
use mibri::prelude::*;

#[vertex]
fn corner(corners: &[Float2], colors: &[Float3]) -> (Float4, Float3) {
    let i = Vertex::index();
    (float4(corners[i].x, corners[i].y, 0.0, 1.0), colors[i])
}

#[fragment]
fn colored(#[input] color: Float3) -> Float4 {
    color.extend(1.0)
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let corners = device.buffer_from(&[Float2::new(-1.0, -1.0), Float2::new(3.0, -1.0), Float2::new(-1.0, 3.0)])?;
let colors = device.buffer_from(&[Float3::new(1.0, 0.0, 0.0); 3])?;
let picture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 64, 64).target())?;

let mut commands = device.commands();
commands.render(&Targets::new(&picture, Load::Clear([0.0; 4])), |pass| {
    pass.draw(corner(&corners, &colors), colored(), DrawState::default(), 0..3, 0..1)
})?;
commands.submit()?;
assert_eq!(picture.read(0)?[..4], [255, 0, 0, 255]);
# Ok(())
# }
```

There are no vertex formats or binding numbers: a vertex shader reads its buffers
itself, with `Vertex::index()` and `Vertex::instance()`.

## Coordinates

They are the same on every backend:

- Clip space: x to the right, y **up**, depth from 0 (near) to 1 (far), all divided by w.
- Devices without rendering hardware leave out triangles with coordinates beyond some 10^19.
- Pixels and textures: (0, 0) is the top left corner.
- Pixel centres lie at one half. `FragmentInput::position()` gives them, the depth,
  and `1 / w`.

## Draws

`pass.draw` takes the shaders, a `DrawState`, a range of vertices and one of
instances. `pass.draw_indexed` takes the vertices' indices from a buffer. `DrawState`
says how colours are blended (`Blend`), whether and how the depth is tested
(`DepthTest`), which side of triangles is left out (`Cull`) and how vertices make
triangles (`Topology`). In a strip the index `u32::MAX` is reserved: some devices start a new
strip there. `pass.scissor` limits the following draws to a rectangle.

Colours have premultiplied alpha. `Blend::Over`, `Add` and `Multiply` are what most pictures need;
`Blend::Factors` takes any two factors, for the other operators of Porter and Duff or for `screen`.

`pass.draw_indirect` and `pass.draw_indexed_indirect` take the numbers of vertices and instances from a
buffer of `DrawArguments` or `IndexedDrawArguments`, a draw for each element. A kernel can write them,
for example to leave out what nobody sees. They need rendering hardware: `DeviceInfo::indirect_draws`
says whether the device has it.

Draws take effect in order, also where they overlap in a pixel.

`Shader::discard()` keeps a pixel from being written, and `Shader::set_depth` replaces
its depth, which needs a depth target and is held to 0 to 1. A pixel whose depth
is NaN is left out. Shaders read buffers and sample textures, but cannot write to them.

Integers passed from the vertex to the fragment shader are not interpolated: the
first vertex of the triangle decides. `f32` values are interpolated with perspective.
All of them together may have 60 numbers of 32 bits.

## Targets

`Targets` names the textures a pass draws to: up to four colours and a depth, with
what happens to their old contents (`Load::Clear` or `Load::Keep`). If a draw of a pass is refused, nothing of the pass is
recorded. `ColorTarget`
draws to a mip level or layer of a texture. A pass cannot sample a texture that it draws to, not even another level of it:
draw to a texture of its own and copy that, or use a kernel. A texture with four samples per pixel
gives smooth edges, and `resolve` averages it into a plain one at the end of the pass.

Say what nobody needs after the pass: `ColorTarget::discard` for samples that were averaged, and
`Targets::discard_depth` for depths that no later pass tests or samples. What the texture holds is undefined then. GPUs of
Apple and of phones draw in tiles, and never write these to memory. On an M5, a pass with four samples took a third of the time.

```rust
use mibri::prelude::*;

# #[vertex]
# fn corner() -> Float4 {
#     let i = Vertex::index();
#     float4((i & 1) as f32 * 4.0 - 1.0, (i >> 1) as f32 * 4.0 - 1.0, 0.5, 1.0)
# }
# #[fragment]
# fn white() -> Float4 {
#     float4(1.0, 1.0, 1.0, 1.0)
# }
# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let format = TextureFormat::RGBA8Unorm;
let picture = device.texture(TextureDescriptor::new(format, 64, 64).target())?;
let samples = device.texture(TextureDescriptor::new(format, 64, 64).target().samples(4))?;
let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 64, 64).target().samples(4))?;

let color = ColorTarget::new(&samples, Load::Clear([0.0; 4])).resolve(&picture).discard();
let targets = Targets::default().color(color).depth(&depth, Load::Clear(1.0)).discard_depth();
let mut commands = device.commands();
commands.render(&targets, |pass| pass.draw(corner(), white(), DrawState::default().depth(), 0..3, 0..1))?;
commands.submit()?;
assert_eq!(picture.read(0)?[..4], [255; 4]);
# Ok(())
# }
```

## Textures

```rust
use mibri::prelude::*;

#[kernel]
fn shrink(from: Texture2D, sampler: Sampler, to: StorageTexture2D) {
    let at = Global::id().xy;
    let size = to.size();
    let place = float2(at.x as f32 + 0.5, at.y as f32 + 0.5) / float2(size.x as f32, size.y as f32);
    to.store(at, from.sample_level(sampler, place, 0.0));
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let large = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 2, 2))?;
large.write(0, &[[0, 0, 0, 0], [100; 4], [100; 4], [200; 4]].concat())?;
let small = device.texture(TextureDescriptor::new(TextureFormat::RGBA32Float, 1, 1).storage())?;
let sampler = device.sampler(SamplerDescriptor::LINEAR)?;
device.run(shrink(&large, &sampler, &small), [1, 1])?;

let texels = small.read(0)?;
let red = f32::from_ne_bytes([texels[0], texels[1], texels[2], texels[3]]);
assert!((red - 100.0 / 255.0).abs() < 0.01);
# Ok(())
# }
```

| Parameter | Texture |
|---|---|
| `Texture2D` | `TextureDescriptor::new(format, width, height)` |
| `Texture2DArray` | `.array(layers)` |
| `Texture3D` | `.volume(depth)` |
| `TextureCube` | `.cube()` |
| `StorageTexture2D` | `.storage()`, which kernels can write |

`sample` chooses the mip level by itself, which only fragment shaders can do. It compares four pixels that form a square, as
`ddx` and `ddy` do, so all four have to get there: under a condition that differs between neighbours the result is undefined. Kernels
and vertex shaders use `sample_level`. `load` reads a texel without a sampler; outside
of the texture it gives zero.

`Texture::write` replaces a whole level. For a part of one, as when a letter joins an atlas or a
tile of a large picture arrives, `Texture::write_region` takes a `TextureRegion` and only sends
that. `read_region` is its counterpart, and `Commands` has both, also from and to buffers:

```rust
use mibri::prelude::*;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let atlas = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 2048, 2048))?;
let letter = [255u8; 12 * 16];
atlas.write_region(TextureRegion::new(100, 40, 12, 16), &letter)?;
assert_eq!(atlas.read_region(TextureRegion::new(99, 40, 2, 1))?, [0, 255]);
# Ok(())
# }
```

A new texture holds zeros. (A new buffer holds anything, also what this program had there before.)

Storage textures have the formats `RGBA8Unorm`, `R16Float`, `RGBA16Float`, `R32Float`
or `RGBA32Float`. A kernel can read a texel and then write it, but what it reads after a
write, its own or another invocation's, is undefined until the kernel has ended: GPUs
keep texels in caches of their own. Use a buffer for such work.

sRGB formats hold colours as screens want them; shaders always see
and give linear ones. Textures of 32-bit floats can only be filtered linearly, and resolved,
where `DeviceInfo::float32_filter` is true.

`Texture::handle` and `Sampler::handle` give a `Handle` that fits into buffers and
structures, so that one draw can choose among any number of textures. In the kernel,
`handle.open()` gives the texture. As for [pointers](kernels.md#pointers) this is
`unsafe`: the texture has to be alive, and the invocation told about it with
`uses_texture` or `uses_sampler`.

## Windows

`Surface` shows pictures in a window of any library that implements
[raw-window-handle](https://docs.rs/raw-window-handle), such as winit:

```rust,ignore
let mut surface = Surface::new(&device, window.clone(), width, height)?;
// For each redraw:
if let Some(frame) = surface.frame()? {
    let mut commands = device.commands();
    commands.render(&Targets::new(&frame.texture, Load::Clear([0.0; 4])), |pass| { /* ... */ })?;
    commands.submit()?;
    surface.present(frame)?;
}
```

Call `resize` when the window changes its size. [examples/window](../examples/window)
is a complete program.

A picture that nobody sees costs as much as any other. Some systems, macOS among them, go on giving frames to a window that is
minimized or covered by others, at the full rate of the display. So a program that draws all the time should stop when
its window library says that the window cannot be seen (`WindowEvent::Occluded` of winit), and draw again when that ends. Mibri does not
decide this by itself: a program that only draws when something changes would lose its last picture. Do not ask for the next redraw at
once if a side of the window is zero, either: `frame` gives `None` without waiting then.

CPU, CUDA and HIP devices have no way to a window. Their frames are copied to a Metal
or Vulkan device that has one, which costs time for each frame.

## Not available

Points and lines, geometry and tessellation shaders, stencil buffers, compressed
textures, and writing to memory from shaders. Lines and points are drawn
as triangles; the rest is usually better done by a kernel.
