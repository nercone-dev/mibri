# Drawing triangles

`mibri::render` draws triangles into pictures. It is made of kernels, so every device draws, and
every device draws the same picture: a GPU through Metal, Vulkan, CUDA, HIP or WebGPU, and the CPU.

```rust
use mibri::prelude::*;
use mibri::render::{Renderer, State, Target};

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct Vertex {
    position: Float2,
    color: Float3,
}

/// Where a vertex lies, and what it carries on to the pixels.
#[function]
fn vertex(vertex: Vertex, _bindings: ()) -> (Float4, Float3) {
    (Vector4::of(vertex.position.x, vertex.position.y, 0.0, 1.0), vertex.color)
}

/// The colour of a pixel, from what the three vertices of its triangle carry.
#[function]
fn fragment(color: Float3, _bindings: ()) -> Float4 {
    Vector4::of(color.x, color.y, color.z, 1.0)
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let picture = Image::<Rgba8>::new(&device, 256, 256)?;
let target = Target::new(&picture)?;
let mut renderer = Renderer::<Vertex, Float3, (), Rgba8>::new(&device, vertex, fragment)?;

let corners = [
    Vertex { position: Float2::new(-1.0, -1.0), color: Float3::new(1.0, 0.0, 0.0) },
    Vertex { position: Float2::new(1.0, -1.0), color: Float3::new(0.0, 1.0, 0.0) },
    Vertex { position: Float2::new(0.0, 1.0), color: Float3::new(0.0, 0.0, 1.0) },
];
target.clear(Rgba8::new(0, 0, 0, 255), 1.0)?;
renderer.draw(&device.buffer_from(&corners)?, None, &(), &target, &State::default())?;

let pixels = picture.read()?;
assert_eq!(pixels[255 * 256], Rgba8::new(254, 0, 0, 255)); // the lower left corner
assert_eq!(pixels[0], Rgba8::new(0, 0, 0, 255)); // beside the triangle
# Ok(())
# }
```

[examples/window](../examples/window) draws a turning triangle, and shows it in a window.

## Shaders

A renderer is made of two [functions](kernels.md#functions), or closures that capture nothing, and
is used for as many draws as you like. `Renderer::<V, A, B, P>` names its types: the vertex, what a
vertex carries, the bindings, and the pixel of the pictures that it draws into.

| Shader | Takes | Gives |
|---|---|---|
| Vertex | A vertex `V`, and the bindings | The position, and what the vertex carries: an `A` |
| Fragment | An `A` for the place of a pixel, and the bindings | The colour: red, green, blue, and how opaque it is |

- **The position** is `(x, y, z, w)` in clip space, as Metal and Vulkan have it: `x / w` and `y / w`
  from -1 to 1 are the picture from the left to the right and from the bottom to the top, and
  `z / w` from 0 to 1 is the depth from the nearest to the farthest. What is nearer than 0 or farther
  than 1 is not drawn. A triangle may reach behind the eye (`w` below zero): what is in front is
  drawn.
- **What a vertex carries** is any type that kernels know. At a pixel, each `f32` in it is mixed
  from the three vertices, as it would look on the surface in space (right in perspective).
  Everything else, as a `u32`, is what the first vertex of the triangle has.
- **The bindings** are what both shaders are given besides: `()`, a `Uniform<T>` (a value), an
  `Image<T>`, a `Buffer<T>`, or a tuple of up to six of these. Shaders get what kernels get for
  them: the value, a `Plane<T>`, a `View<T>`. Other bindings in the next draw cost nothing.

```rust
use mibri::prelude::*;
use mibri::render::{Renderer, State, Target};
use mibri::Uniform;

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct View {
    scale: f32,
    brightness: f32,
}

#[function]
fn vertex(corner: Float2, bindings: (View, Plane<Rgba8>)) -> (Float4, Float2) {
    let (view, _) = bindings;
    let place = Vector2::of(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    (Vector4::of(corner.x * view.scale, corner.y * view.scale, 0.0, 1.0), place)
}

/// The picture at a place from 0 to 1 across it.
#[function]
fn fragment(place: Float2, bindings: (View, Plane<Rgba8>)) -> Float4 {
    let (view, picture) = bindings;
    let size = Vector2::of(picture.width() as f32, picture.height() as f32);
    picture.sample(place * size) * (view.brightness / 255.0)
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let picture = Image::from_pixels(&device, 1, 1, &[Rgba8::new(200, 100, 50, 255)])?;
let target = Target::new(&Image::<Rgba8>::new(&device, 64, 64)?)?;
let mut renderer = Renderer::<Float2, Float2, (Uniform<View>, Image<Rgba8>), Rgba8>::new(&device, vertex, fragment)?;

// A square of two triangles, in the middle half of the target, at half the brightness.
let corners = [Float2::new(-1.0, -1.0), Float2::new(1.0, -1.0), Float2::new(1.0, 1.0), Float2::new(-1.0, 1.0)];
let (corners, indices) = (device.buffer_from(&corners)?, device.buffer_from(&[0u32, 1, 2, 0, 2, 3])?);
let bindings = (Uniform(View { scale: 0.5, brightness: 0.5 }), picture);
renderer.draw(&corners, Some(&indices), &bindings, &target, &State::default())?;

let pixels = target.color().read()?;
assert_eq!(pixels[32 * 64 + 32], Rgba8::new(100, 50, 25, 128));
assert_eq!(pixels[8 * 64 + 8], Rgba8::new(0, 0, 0, 0));
# Ok(())
# }
```

## Targets

A `Target` is a picture of colours, and with `Target::with_depth` a picture of depths (`Image<f32>`)
of the same size. `Target::clear` sets both. A side has at most 65536 pixels.

Colours are drawn into `Image<Rgba8>` (rounded, and cut off at 0 and 255) and `Image<Float4>` (as
they are). Implement `Pixel` for a type of your own to draw into pictures of it.

## State

| Field of `State` | | By default |
|---|---|---|
| `cull` | Leaves out triangles that show their `Front` or their `Back` | `None` |
| `front` | The direction in which the vertices of a triangle that shows its front go around it on the screen | `CounterClockwise` |
| `blend` | `None`: the colour takes the place of the pixel. `Over`: it lies over the pixel, as `Color::over` (colours are multiplied by how opaque they are). `Add`: it is added | `None` |
| `depth_test` | A fragment is only drawn where it is nearer than the depth of its pixel | `true` |
| `depth_write` | The depth of a fragment that is drawn becomes that of its pixel | `true` |

Without a picture of depths nothing is tested or written.

## Which pixels are drawn

The rules are exact, and the same on every device:

- A vertex is moved to the nearest place on a grid of 256 steps in each pixel (beyond 65536 pixels,
  to the nearest one that an `f32` holds), if its `w` is from 1e-18 to 1e18, it lies within 2^21
  pixels of the first pixel, and its depth is not beyond 1e18.
- A triangle covers the pixels whose middle lies inside of it. A middle that lies on an edge
  belongs to the triangle if the edge is its left one, or a level one at its top. So of two triangles
  that share an edge, exactly one draws each pixel along it.
- Triangles are drawn in the order of the indices: where they overlap, a later one is blended over
  an earlier one, and of two at the same depth the earlier one stays.
- The depth of a pixel lies between the depths of the three vertices. So triangles whose vertices
  all have one depth have exactly that depth everywhere, and a vertex whose `z` is its `w` has the
  depth 1, which is still drawn.
- An index that names no vertex, and a position that is no number, give a triangle that is not
  drawn.

Edges that end at a vertex outside of the grid (behind the eye, or very far away) are computed with
floats. They still never leave a gap to a neighbour or draw a pixel twice, and pass exactly through
their other vertex if that one is on the grid. The depths of such triangles are right to about five
digits.

Colours and depths have the same bits on every device, as long as the shaders use nothing that
[devices round differently](kernels.md#arithmetic): the renderer itself divides with
`Portable::recip` and `Portable::div`, which every device rounds alike.

The pictures of the target must not be among the bindings: pixels are drawn at the same time.

## Showing pictures in a window

A `Surface` shows an `Image<Rgba8>` in a window, whether a renderer drew it or any other kernel.
Mibri opens no windows: a library such as [winit](https://crates.io/crates/winit) or SDL does, and
hands out what `Window` names.

```rust,no_run
use mibri::prelude::*;
use mibri::{Surface, Window};

# fn view() -> *mut std::ffi::c_void { std::ptr::null_mut() }
# fn main() -> mibri::Result<()> {
let device = Device::new()?;
// SAFETY: the window is one of AppKit, and stays open longer than the surface.
let mut surface = unsafe { Surface::new(&device, Window::AppKit { view: view() }, true) }?;
let picture = Image::<Rgba8>::new(&device, 1280, 720)?;
loop {
    // (Draw into the picture here.)
    surface.show(&picture)?;
}
# }
```

- **Size.** A picture is scaled to the window. One that has the size of the window in its pixels is
  the fastest and the sharpest, so make a new one when the size of the window changes. On Wayland a
  window has no size of its own, and takes that of the picture.
- **Pace.** With `vsync`, `show` waits for the screen where frames come faster than it takes them.
- **Order.** The picture can be drawn over as soon as `show` returns.
- **Devices.** Metal and Vulkan reach windows themselves. Pictures of the CPU, of CUDA and of HIP are
  copied to such a device, and without one `Surface::new` is an `Error::Unavailable`.
- In a browser, `Window::Canvas` is [a canvas of the page](web.md#pictures-in-a-canvas).
- `Window::Headless` is no window: frames are thrown away. It is for tests.

[examples/window](../examples/window) is a whole program.

## Cost

A draw is about a dozen runs of kernels: one invocation for each vertex, a few for each triangle,
and one for each tile (4 by 4 pixels on GPUs, 16 by 16 on processors), which draws the triangles that
reach it. A pixel only looks at triangles that reach its tile, or at large ones that reach the 16 by
16 tiles around it.

The least times of a draw with depths into 1280 by 720 pixels, with clearing, in milliseconds:

| Triangles | Apple M5, Metal | RX 9060 XT, Vulkan | Apple M5, CPU | Ryzen 9 5900XT, CPU |
|---|---|---|---|---|
| 2, over the whole picture | 0.4 | 0.5 | 2.1 | 1.8 |
| 10,000 of about 10 pixels | 0.8 | 0.6 | 2.0 | 1.7 |
| 100,000 of about 10 pixels | 2.8 | 2.1 | 13 | 11 |

The parts of a GPU that are made for triangles are two to five times as fast. Kernels cannot use
them, and they draw a different picture on each GPU.

- **Memory.** For each vertex 32 bytes and what it carries, for each triangle 104 bytes, for each
  tile 8 bytes, and 4 bytes for each tile that a triangle reaches. The renderer keeps this between
  draws.
- **One number is read back** in a draw that could need more room than the lists of the tiles have:
  one whose triangles times 64 (or times the blocks of 16 by 16 tiles, if these are more) are more
  than the entries of the lists, which are 65536 at first. Reading waits for the device. Draws of a
  few hundred triangles, as in a user interface, read nothing.
- **Kernels.** The shaders, the pixel type, the blending, whether depths are tested and written,
  and whether there are indices are compiled into the kernels. A [build
  script](precompiling.md) that draws once with each combination has them all.

`Renderer::tile` is the size of the tiles, and `Renderer::limit` the most entries of the lists:
triangles that need more are drawn in several parts, each with its own runs.

## What is not there

Lines and points, several samples for each pixel, pictures in several sizes (mip maps), fragments
that leave their pixel as it is, and more than one picture of colours. What of this a program needs
can be written as kernels of its own, which read and write the same pictures.
