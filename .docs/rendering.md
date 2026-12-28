# Rendering

## Shaders

A vertex or fragment shader is recorded like a kernel. Its results are variables of the
`ir::Interface`: position, varyings, colours, depth. Metal and Vulkan make a pipeline of
the two, one for each combination of formats, samples and `DrawState`, when a draw first
needs it.

Shaders cannot write to memory. Hardware may run them more often than there are pixels,
or not at all for hidden ones, so that the result would differ between devices.

## The rasterizer

CPU, CUDA and HIP have no rendering hardware that Mibri can reach. `render/raster` draws with
kernels, in the kernel language, so there is one rasterizer for the three. The shaders
of the user are recorded into its kernels.

A draw is split into batches that fit into `DeviceOptions::raster_memory`. Each batch runs
two kernels:

1. **Setup** has an invocation for each triangle. It runs the vertex shader three times,
   stores the corners and varyings, and marks the triangle in the bit masks of the columns and
   of the rows of 8x8 tiles it may touch.
2. **Fill** has a workgroup for each tile. One subgroup looks for the triangles that are in the masks
   of both the tile's column and its row, and that have no edge which keeps them out of the tile
   (`may_touch`). It writes them to shared memory, up to 2048 at a time. The workgroup goes
   through them in order, tests coverage and depth, runs the fragment shader and blends. Colours
   stay in registers until the tile is done.

Draws after each other that have the same shaders and state, and few triangles, are one batch
(`Rasterizer::draw_together`). What differs between them is in a table (`Member`): scissor, vertices,
instances, and the argument blocks of the shaders. The shaders read their arguments from there
(`Builder::with_arguments_at`), without knowing it. What a shader takes from there is compared with the
arguments it was given, as for every kernel: otherwise a number could be taken for an address. Each batch looks at all tiles, so 10,000 small draws
took 2.1 s with HIP on an RX 9060 XT, and take 0.04 s in one batch. Draws that take turns with others
gain nothing. A kernel for several pairs of shaders at once would help them, but each
new combination would have to be compiled, which HIP needs half a second for.

Because each tile belongs to one workgroup and takes its triangles in order, blending
needs no atomics and has the order the API promises. Invocations are arranged so that four
lanes are always a square of pixels, which gives derivatives.

Decisions:

- **On processors a clear makes one texel and repeats it.** Each texel was encoded by itself, though all are the same. For a target
  in sRGB of 1920 x 1080 this took a core of an M5 14.9 ms, and now 0.4. Only processors do it (`Rasterizer::repeats`): with HIP on an RX 9060 XT
  the other kernel takes 2 to 4 microseconds, and saves nothing.
- **sRGB is computed with roots instead of powers everywhere** (`Texels::srgb_from_linear`, `Texels::linear`), not only for blending. Over all
  numbers from 0 to 1 the result is off by 0.003 codes at most, beside the rounding. Direct3D allows graphics cards 0.1.
- **Processors do not read old colours if new ones replace them.** Only pixels that changed are written. With several samples
  some of a pixel may stay, so they are read there. The three together made a triangle on a target of that size six times as fast on a
  processor. GPUs go on reading: with HIP on an RX 9060 XT a triangle on 800 x 600 pixels took 211 microseconds without, and 153 with it. That was
  the same each time, and why is not known.
- **Corners are scaled by a power of two** for the edges, so that the largest w is near 1. The area
  has the size of w cubed, and left the range of `f32` for w beyond 10^13. A power of two changes
  no digit, so the promises about shared edges hold.
- **Blended colours are rounded to the target's format after each triangle.** Otherwise the
  picture depends on how many triangles a batch has. This happens for each triangle and sample, so
  `Texels::round` avoids the way through bits, and has roots in place of the powers of sRGB: with
  those, blending took 17 times as long as without rounding.
- **Homogeneous edge functions instead of clipping.** Triangles that cross the plane
  w = 0 need no new corners.
- **The factors of the edges are differences of products computed with twice the digits**
  (`mul_add` gives what rounding lost), from the clip-space corners. With plain products,
  edges moved by pixels when corners were a hundred thousand screens away.
- **Both triangles at an edge get exactly opposite factors**, because exchanging the products
  only changes the sign, and a tie rule gives the pixel to one of them. No pixel at a shared
  edge is drawn twice or left out. Each side is still rounded by itself, so this ends with triangles
  thinner than about a thousandth of a pixel, where the three no longer fit together. Hardware avoids
  that by moving corners to a grid of 1/256 of a pixel.
- **Depth and varyings are measured from one corner.** As weighted sums of all three, a flat triangle
  had depths that differed in the last digit, and a layer drawn over another one at the same depth
  lost a quarter of its pixels.
- **Squares that are not hit get the values of a corner.** A subgroup runs the shader for all of its squares of four pixels if one is
  hit. Beside a triangle that reaches to the horizon interpolated values grow without a limit, so a loop that counts up to
  one of them ran for a third of a second, or for ever, where hardware would not have started it. Pixels in a square that is hit keep their own,
  as with hardware: derivatives need them.
- **Blending in halves rounds small numbers to steps of 2^-24** (`Texels::round`), and not only to eleven digits. Otherwise
  the sum of many depended on how they were divided into batches.
- **Bit masks instead of lists**: their size is known before, so a batch never overflows. Lists
  would need a second try when they do not fit.
- **Masks of columns and rows instead of tiles.** What a triangle may touch is a rectangle of tiles,
  which is just where its columns and rows meet. For 1920 x 1080 that takes 375 masks, not 32,400.
  With one for each tile, a batch of 32 MiB had room for 7,000 triangles, so that large draws went
  over all pixels again and again. And triangles of more than 64 tiles had to be looked at by every
  tile: 10,000 of middle size took a hundred times as long as now.
- **Processors only fill the tiles between the outermost marks** (`Rasterizer::measure`). A draw had
  a workgroup for each tile of the target, 32,400 of them, also if it was a letter: 200 draws of
  one small rectangle took 940 ms on an M5, now 2. The number of tiles is known when setup is done,
  so the dispatch is indirect. That is free on a processor. CUDA and HIP have no such dispatch, and
  would have to wait for every draw; there all tiles look at their masks.
- **`may_touch` needs no margin.** It computes the side of the farthest sample place in the same way
  as `shade_pixel` does for each sample. Rounding keeps the order of numbers, so no sample gets
  more. Change both together.
- **Processors and GPUs look for triangles in different ways** (`find_alone`, `find_together`). One
  after the other is best for a processor, but took a GPU nearly three times as long as one word of
  the summary for each lane. Choosing between them in the kernel, by the number of triangles, was
  slower on a GPU than always taking the second.

Indirect draws need rendering hardware (`DeviceInfo::indirect_draws`). The rasterizer has to know the
number of triangles when it makes its scratch memory and decides how many batches there are.
Where they exist, a kernel limits the indices to the buffer before the pass (`Pass::limit`), because
no driver has to check them.

It aims at right pictures. On a large GPU it draws tens of millions of small triangles each
second, one order of magnitude below the hardware.

## Textures without hardware

`TextureModel::Memory` devices keep texels in packed rows. `texture/texels.rs` holds the code for
formats, addressing, filtering and mip levels, in the kernel language. At the corner of a cube three faces meet, and the three texels there share the
weight of the missing one, which is the mean that Vulkan recommends. The tests compare
all backends with a reference on the host.

## Windows

Only Metal and Vulkan can show pictures. `Surface` of another device opens one of them as
its *presenter* and copies each frame through the host (`Texture::read_with` saves the copy to a vector in between). Sharing memory between, say, CUDA
and Vulkan is possible and would save the copies, at the price of an interoperation
extension for each pair. Mibri does not do it yet.

A window that nobody sees still gets frames from macOS. To give `None` for it was considered, since it would save every program the trouble. But a
program that only draws when something changes would lose its last picture, and one that asks for the next redraw at once, as many do, would keep a
processor busy. So `docs/rendering.md` says what to do, and the example does it.

`CAMetalLayer::framebufferOnly` stays off, so that frames can be read. It was suspected to cost something: measured in turns, in a window, it made no
difference on an M5.

A surface has an sRGB format, so that shaders give linear colours everywhere.
`Surface` keeps the window alive, because the driver uses it until the swapchain is gone.
