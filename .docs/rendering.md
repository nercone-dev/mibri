# Rendering

A program records a pass with `Commands::render`. What becomes of it depends on `Target::textures`:

```text
Pass                 render/pass.rs: draws, checked and kept (draw.rs, state.rs, attachments.rs)
   |
   +-- Hardware      render/hardware.rs: one Command::Render, for Metal and Vulkan
   +-- Rasterizer    render/raster/: kernels, for the CPU, CUDA and HIP
```

Metal and Vulkan also have textures and windows of their own. For the others, `texture/texels/`
samples textures in kernels, and a window needs a second device.

## Shaders

A vertex or fragment shader is recorded like a kernel. Its results are variables of the
`ir::Interface`: position, varyings, colours, depth. Metal and Vulkan make a pipeline of the two,
one for each combination of formats, samples and `DrawState`, when a draw first needs it
(`Device::pair`).

Shaders cannot write to memory. Hardware may run them more often than there are pixels, or not at
all for hidden ones, so the result would differ between devices.

## The rasterizer

CPU, CUDA and HIP have no rendering hardware that Mibri can reach. `render/raster.rs` draws with
kernels, in the kernel language, so there is one rasterizer for the three. The shaders of the user
are recorded into its kernels (`raster/shader.rs`).

It aims at right pictures. On a large GPU it draws tens of millions of small triangles each second,
one order of magnitude below the hardware.

A pass takes these steps, each in a file of its own:

| Step | File | What happens |
|---|---|---|
| Clear | `target.rs` | |
| Batch | `batch.rs`, `merge.rs` | Draws are divided by the memory that their triangles take (`DeviceOptions::raster_memory`). Small draws are merged |
| Setup | `setup.rs`, `edges.rs`, `masks.rs` | A kernel with an invocation for each triangle. It runs the vertex shader three times, stores the corners and varyings, and marks the triangle in the bit masks of the columns and of the rows of 8x8 tiles that it may touch |
| Fill | `fill.rs` | A kernel with a workgroup for each tile, which does the next three |
| - Search | `search.rs` | One subgroup looks for the triangles that are in the masks of both the tile's column and its row, and that no edge keeps out of the tile (`Search::may_touch`). It writes them to shared memory, up to 2048 at a time |
| - Shade | `shade.rs` | The workgroup goes through them in order, tests coverage and depth, and runs the fragment shader |
| - Blend | `blend.rs` | Colours stay in registers until the tile is done |
| Resolve | `target.rs` | Samples become pixels |

`scratch.rs` is the memory between setup and fill.

Each tile belongs to one workgroup and takes its triangles in order. So blending needs no atomics,
and has the order that the API promises. Invocations are arranged so that four lanes are always a
square of pixels, which gives derivatives.

### Which tiles a triangle touches

- **Bit masks instead of lists.** Their size is known before, so a batch never overflows. Lists
  would need a second try when they do not fit.
- **Masks of columns and rows instead of tiles.** What a triangle may touch is a rectangle of tiles,
  which is just where its columns and rows meet. For 1920 x 1080 that takes 375 masks, not 32,400.
  With one for each tile, a batch of 32 MiB had room for 7,000 triangles, so that large draws went
  over all pixels again and again. And triangles of more than 64 tiles had to be looked at by every
  tile: 10,000 of middle size took a hundred times as long.
- **`Search::may_touch` needs no margin.** It computes the side of the farthest sample place in the
  same way as `Triangle::weigh` does for each sample. Rounding keeps the order of numbers, so no
  sample gets more. Change both together.
- **Processors and GPUs search in different ways** (`Search::find_alone`, `Search::find_together`).
  One word of the summary after the other is best for a processor, but took a GPU nearly three times
  as long as one word for each lane. Choosing between them in the kernel, by the number of
  triangles, was slower on a GPU than always taking the second.
- **Processors only fill the tiles between the outermost marks** (`Masks::measure`). With a
  workgroup for each of the 32,400 tiles of a target, 200 draws of one small rectangle, such as
  letters, took 940 ms on an M5; now they take 2. The number of tiles is known when setup is done,
  so the dispatch is indirect. That is free on a processor. CUDA and HIP have no such dispatch, and
  would have to wait for every draw; there all tiles look at their masks.

- **What is beyond a plane as a whole is left out** (`Pipeline::is_visible`), whatever the signs of
  its w are. The bounds of a triangle with a corner behind the eye are not known, so it is marked in
  all tiles. Ground around the viewer has many of these behind and beside the view: with 720,000
  triangles a picture took 72 ms on an M5, and 12 like this.

### Edges

- **Homogeneous edge functions instead of clipping.** Triangles that cross the plane w = 0 need no
  new corners.
- **The factors of the edges are differences of products with twice the digits** (`Edge::between`;
  `mul_add` gives what rounding lost), from the corners in clip space. With plain products, edges
  moved by pixels when corners were a hundred thousand screens away.
- **Both triangles at an edge get exactly opposite factors**, because exchanging the products only
  changes the sign, and a tie rule gives the pixel to one of them. No pixel at a shared edge is
  drawn twice or left out. Each side is still rounded by itself, so this ends with triangles thinner
  than about a thousandth of a pixel, where the three no longer fit together. Hardware avoids that
  by moving corners to a grid of 1/256 of a pixel.
- **Corners are scaled by a power of two** (`Edge::scale`), so that the largest w is near 1. The
  area has the size of w cubed, and leaves the range of `f32` for w beyond 10^13. A power of two
  changes no digit, so the promises about shared edges hold.
- **Depth and varyings are measured from one corner.** As weighted sums of all three, a flat
  triangle had depths that differed in the last digit, and a layer drawn over another one at the
  same depth lost a quarter of its pixels. The depth of the corner is held to 0 to 1
  (`Triangle::new`): that of one just before the eye can be 10^5, which left no digits for the rest.
- **Near and far are asked before the division** (`Triangle::is_between_planes`). A quotient that is
  rounded to 1.0000001 took pixels from edges that lie on the plane.
- **Squares that are not hit get the values of a corner** (`Pipeline::bounded`). A subgroup runs the
  shader for all of its squares of four pixels if one is hit. Beside a triangle that reaches to the
  horizon, interpolated values grow without a limit. A loop that counts up to one of them ran for a
  third of a second, or for ever, where hardware would not have started it. Pixels in a square that
  is hit keep their own values, as with hardware, because derivatives need them.

### Colours

- **Blended colours are rounded to the target's format after each triangle** (`Texels::round`).
  Otherwise the picture would depend on how many triangles a batch has. This happens for each
  triangle and sample, so the function avoids the way through bits.
- **sRGB is computed with roots instead of powers** (`texture/texels/srgb.rs`). With powers,
  blending took 17 times as long as without rounding. Over all numbers from 0 to 1 the result is off
  by 0.003 codes at most, beside the rounding. Direct3D allows graphics cards 0.1.
- **Blending in halves rounds small numbers to steps of 2^-24**, and not only to eleven digits.
  Otherwise the sum of many depends on how they were divided into batches.
- **On processors a clear makes one texel and repeats it** (`TargetMemory::clear`). To encode each
  texel by itself, though all are the same, took a core of an M5 14.9 ms for a target in sRGB of
  1920 x 1080, and takes 0.4 like this. On GPUs it saves nothing: with HIP on an RX 9060 XT the one
  kernel takes 2 to 4 microseconds.
- **Processors do not read old colours if new ones replace them** (`Pipeline::load_targets`), and
  write only pixels that changed. With several samples some of a pixel may stay, so they are read
  there. Together with the clear this made a triangle on a target of that size six times as fast on
  a processor. GPUs go on reading: with HIP on an RX 9060 XT a triangle on 800 x 600 pixels took 211
  microseconds without, and 153 with it. That was the same each time, and why is not known.

### Many small draws

Each batch looks at all tiles, so 10,000 small draws took 2.1 s with HIP on an RX 9060 XT. They take
0.04 s in one batch. Draws after each other that have the same shaders and state, and few triangles,
are therefore merged (`Rasterizer::draw_merged`).

What differs between them is in a table (`MergedDraw`): scissor, vertices, instances, and the
argument blocks of the shaders. The shaders read their arguments from there without knowing it
(`Builder::with_arguments_at`). What a shader takes is compared with the arguments it was given, as
for every kernel; otherwise a number could be taken for an address.

Draws that take turns with others gain nothing. A kernel for several pairs of shaders at once would
help them, but each new combination would have to be compiled, which takes HIP half a second.

## Indirect draws

They need rendering hardware (`DeviceInfo::indirect_draws`). The rasterizer has to know the number
of triangles when it makes its scratch memory and decides how many batches there are. Where indirect
draws exist, a kernel limits their indices to the buffer before the pass (`Pass::limit`), because no
driver has to check them.

## Textures without hardware

Devices with `TextureModel::Memory` keep texels in packed rows. `texture/texels/` has the code for
formats (`encoding.rs`), and for addressing, filtering and mip levels (`sampling.rs`), in the kernel
language.

At the corner of a cube three faces meet. The three texels there share the weight of the missing
one, which is the mean that Vulkan recommends. The tests compare all backends with a reference on
the host (`tests/textures/reference.rs`).

## Windows

Only Metal and Vulkan can show pictures. `Surface` of another device opens one of them as its
*presenter*, and copies each frame through the host. (`Texture::read_with` saves the copy to a
vector in between.) Sharing memory between, say, CUDA and Vulkan is possible and would save the
copies, at the price of an interoperation extension for each pair. Mibri does not do it yet.

- **A window that nobody sees** still gets frames from macOS. To give `None` for it was considered,
  since it would save every program the trouble. But a program that only draws when something
  changes would lose its last picture, and one that asks for the next redraw at once, as many do,
  would keep a processor busy. So `docs/rendering.md` says what to do, and `examples/window` does
  it.
- **`CAMetalLayer::framebufferOnly` stays off**, so that frames can be read. It was suspected to
  cost something. Measured in turns, in a window, it made no difference on an M5.
- **A surface has an sRGB format**, so that shaders give linear colours everywhere.
- **`Surface` keeps the window alive**, because the driver uses it until the swapchain is gone.

What the drivers do with windows is in [vulkan.md](backends/vulkan.md#windows) and
[metal.md](backends/metal.md#windows).
