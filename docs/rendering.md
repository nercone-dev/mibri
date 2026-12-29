# Rendering

Shaders are written like [kernels](kernels.md). A vertex shader gives a position in clip space, and
may give a value for the fragment shader as well. A fragment shader gives a colour.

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

There are no vertex formats or binding numbers. A vertex shader reads its buffers itself, with
`Vertex::index()` and `Vertex::instance()`.

Metal and Vulkan devices draw with their hardware. CPU, CUDA and HIP devices draw with kernels of
Mibri. [performance.md](performance.md#rendering) says what that is good for.

## Coordinates

They are the same on every backend:

- Clip space: x to the right, y **up**, depth from 0 (near) to 1 (far), all divided by w.
- Pixels and textures: (0, 0) is the top left corner.
- Pixel centres lie at one half. `FragmentInput::position()` gives them, the depth, and `1 / w`.

## Shaders

| Function | |
|---|---|
| `Shader::discard()` | Keeps a pixel from being written |
| `Shader::set_depth(depth)` | Replaces the depth of a pixel. It needs a depth target, and is held to 0 to 1 |
| `FragmentInput::is_front()` | Whether the vertices of the triangle go around counter-clockwise on the target |
| `Shader::ddx(value)`, `ddy` | The difference to the neighbouring pixel. See [sampling](#textures) for a condition |

- A fragment shader gives a tuple of up to four colours if the pass has several targets.
- For a pass that only has a depth, as for shadows, it has no result: `#[fragment] fn shadow() {}`.
- `f32` values that go from the vertex to the fragment shader are interpolated with perspective.
  Integers are not interpolated: the first vertex of the triangle decides. All of these values
  together may have 60 numbers of 32 bits.
- Shaders read buffers and sample textures, but cannot write to them.

## Draws

| Function of the pass | |
|---|---|
| `draw(vertex, fragment, state, vertices, instances)` | Draws a range of vertices for a range of instances |
| `draw_indexed` | Takes the indices of the vertices from a buffer |
| `draw_indirect`, `draw_indexed_indirect` | Take the numbers of vertices and instances from a buffer, see [below](#draws-that-a-kernel-decides) |
| `scissor(x, y, width, height)` | Limits the following draws to a rectangle |

`DrawState` says how a draw is done:

| Field | |
|---|---|
| `blend` | How the new colour meets the old one: `Blend::Replace`, `Over`, `Add` or `Multiply`. `Blend::Factors` takes any two factors, for the other operators of Porter and Duff or for `screen`. Colours have premultiplied alpha |
| `depth` | Whether and how the depth is tested. `DrawState::default().depth()` keeps the nearest pixel, and `DepthTest` describes everything else |
| `cull` | Which side of the triangles is left out |
| `topology` | Whether the vertices make single triangles or a strip |

Draws take effect in order, also where they overlap in a pixel.

Details:

- In a strip, the index `u32::MAX` is reserved: some devices start a new strip there.
- A pixel whose depth is NaN is left out.
- Devices without rendering hardware leave out triangles with coordinates beyond some 10^19.
- If a draw of a pass is refused, nothing of the pass is recorded.

### Draws that a kernel decides

`pass.draw_indirect` and `pass.draw_indexed_indirect` make a draw for each element of a buffer of
`DrawArguments` or `IndexedDrawArguments`. A kernel can write this buffer, for example to leave out
what nobody sees. These draws need rendering hardware: `DeviceInfo::indirect_draws` says whether the
device has it.

## Targets

`Targets` names the textures that a pass draws to: up to four colours and a depth. For each one it
says what happens to the old contents, `Load::Clear` or `Load::Keep`. `ColorTarget` can name a mip
level or layer of a texture.

A texture with four samples per pixel gives smooth edges. `resolve` averages it into a plain texture
at the end of the pass.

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

**Say what nobody needs after the pass.** Use `ColorTarget::discard` for samples that were averaged,
and `Targets::discard_depth` for depths that no later pass tests or samples. The contents of the
texture are undefined then. GPUs of Apple and of phones draw in tiles, and never write these
textures to memory. On an M5, this cut the time of a pass with four samples to a third.

A pass cannot sample a texture that it draws to, not even another level of it. Draw to a separate
texture and copy that, or use a kernel.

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

The kind of parameter decides which texture it takes:

| Parameter | Texture |
|---|---|
| `Texture2D` | `TextureDescriptor::new(format, width, height)` |
| `Texture2DArray` | `.array(layers)` |
| `Texture3D` | `.volume(depth)` |
| `TextureCube` | `.cube()` |
| `StorageTexture2D` | `.storage()`, which kernels can write |

Shaders and kernels read textures in three ways:

| Function | |
|---|---|
| `sample` | Chooses the mip level by itself. Only for fragment shaders |
| `sample_level` | Samples the level that you give. For kernels and all shaders |
| `load` | Reads one texel without a sampler. Outside of the texture it gives zero |

`sample`, `ddx` and `ddy` compare four pixels that form a square, so all four have to get there.
Under a condition that differs between neighbours, the result is undefined.

sRGB formats hold colours as screens want them. Shaders always see and give linear ones.

A new texture holds zeros. (A new buffer does not: it can [hold
anything](buffers.md#creating-buffers).)

### Copying texels

`Texture::write` and `Texture::read` copy a whole mip level, given by its number, or a
`TextureRegion`. A region is a part of a level, for example a letter that joins an atlas, or a tile
of a large picture. `Commands::write_texture`, `copy_buffer_to_texture` and `copy_texture_to_buffer`
take the same.

A buffer or slice for texels has exactly as many bytes as the level or region. It starts at a
multiple of four bytes and of the size of a texel.

```rust
use mibri::prelude::*;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let atlas = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 2048, 2048))?;
let letter = [255u8; 12 * 16];
atlas.write(TextureRegion::new(100, 40, 12, 16), &letter)?;
assert_eq!(atlas.read(TextureRegion::new(99, 40, 2, 1))?, [0, 255]);
# Ok(())
# }
```

Texels are packed: rows from the top, layer after layer. A texture with several samples per pixel
cannot be copied; resolve it.

### Storage textures

Storage textures have the format `RGBA8Unorm`, `R16Float`, `RGBA16Float`, `R32Float` or
`RGBA32Float`.

A kernel can read a texel and then write it. What it reads after a write, its own or that of another
invocation, is undefined until the kernel has ended, because GPUs keep texels in caches of their
own. Use a buffer for such work.

### Filtering 32-bit floats

Textures of 32-bit floats can be filtered linearly and resolved only where
`DeviceInfo::float32_filter` is true.

### Choosing among many textures

`Texture::handle` and `Sampler::handle` give a `Handle` that fits into buffers and structures. So
one draw can choose among any number of textures. In the kernel, `handle.open()` gives the texture.
As for [pointers](kernels.md#pointers), this is `unsafe`: the texture has to be alive, and you have
to name it to the invocation with `uses_texture` or `uses_sampler`.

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

- Some systems want `Surface::new` to be called on the main thread.
- Call `resize` when the window changes its size.
- Frames wait for the display. `set_vsync(false)` turns that off.
- `frame` gives `None` if the window cannot show a picture at the moment. Try again at the next
  redraw. If a side of the window is zero, it gives `None` without waiting, so do not ask for the
  next redraw at once then.
- CPU, CUDA and HIP devices have no way to a window. Their frames are copied to a Metal or Vulkan
  device that has one, which costs time for each frame.

[examples/window](../examples/window) is a complete program.

### Windows that nobody sees

A picture that nobody sees costs as much as any other. Some systems, among them macOS, keep giving
frames to a window that is minimized or covered by others, at the full rate of the display. So a
program that draws all the time should stop when its window library says that the window cannot be
seen (`WindowEvent::Occluded` of winit), and draw again when that ends. Mibri does not decide this
by itself, because a program that only draws when something changes would lose its last picture.

## Not available

Points and lines, geometry and tessellation shaders, stencil buffers, compressed textures, and
writing to memory from shaders. Draw lines and points as triangles. The rest is usually better done
by a kernel.
