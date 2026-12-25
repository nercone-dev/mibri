# Rendering

## Shaders

A vertex or fragment shader is recorded like a kernel. Its results are variables of the
`ir::Interface`: position, varyings, colours, depth. Metal and Vulkan make a pipeline of
the two, one for each combination of formats, samples and `DrawState`, when a draw first
needs it.

Shaders cannot write to memory. Hardware may run them more often than there are pixels,
or not at all for hidden ones, so that the result would differ between devices.

## The rasterizer

CPU, CUDA and HIP have no rendering hardware that Mibri can reach. `raster.rs` draws with
kernels, in the kernel language, so there is one rasterizer for the three. The shaders
of the user are recorded into its kernels.

A draw is split into batches that fit into `DeviceOptions::raster_memory`. Each batch runs
two kernels:

1. **Setup** has an invocation for each triangle. It runs the vertex shader three times,
   stores the corners and varyings, and marks the triangle in a bit mask of every 8x8 tile
   it may touch. Triangles that touch more than 64 tiles go to one common mask.
2. **Fill** has a workgroup for each tile. It goes through the marked triangles in order,
   tests coverage and depth, runs the fragment shader and blends. Colours stay in
   registers until the tile is done.

Because each tile belongs to one workgroup and takes its triangles in order, blending
needs no atomics and has the order the API promises. Invocations are arranged so that four
lanes are always a square of pixels, which gives derivatives.

Decisions:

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
  edge is drawn twice or left out.
- **Bit masks instead of lists** for tiles: their size is known before, so a batch never
  overflows. Lists would need less memory for many small triangles, and a second try
  when they do not fit.

It aims at right pictures. On a large GPU it draws tens of millions of small triangles each
second, one order of magnitude below the hardware.

## Textures without hardware

`TextureModel::Memory` devices keep texels in packed rows. `texels.rs` holds the code for
formats, addressing, filtering and mip levels, in the kernel language. The tests compare
all backends with a reference on the host.

## Windows

Only Metal and Vulkan can show pictures. `Surface` of another device opens one of them as
its *presenter* and copies each frame through the host. Sharing memory between, say, CUDA
and Vulkan is possible and would save the copies, at the price of an interoperation
extension for each pair. Mibri does not do it yet.

A surface has an sRGB format, so that shaders give linear colours everywhere.
`Surface` keeps the window alive, because the driver uses it until the swapchain is gone.
