# The renderer

`src/render/` draws triangles with kernels alone, through the public API. Nothing in it knows a
backend. [docs/rendering.md](../docs/rendering.md) says what it promises; this page says how it
keeps the promises, and why it is built this way.

## The passes of a draw

| Run | Invocations | What it does |
|---|---|---|
| `Shade` (made by hand, with the vertex shader) | Vertices | Writes a `Corner` (the vertex on the screen) and what the vertex carries |
| `Triangle::setup` | Triangles | Writes a `Triangle`: three edges, weights, depths, the box of pixels |
| `Buffer::fill` | Tiles and blocks | Zeros the counts |
| `Triangle::bin`, counting | Triangles | Adds one to the count of each tile, or block of tiles, that the triangle reaches (atomic) |
| `Scan::exclusive` (several runs) | Tiles and blocks | Turns the counts into the starts of the lists; the element behind the last tile is the sum |
| `Triangle::bin`, appending | Triangles | Takes a place in the list of each tile (atomic), and writes its number there |
| `Tile::sort` | Tiles and blocks | Sorts each list |
| `Raster` (made by hand, with the fragment shader) | Tiles | Goes through the lists of its tile and its block, and draws the triangles pixel by pixel (`Tile::draw`) |

The two kernels that are made by hand only declare parameters and call `#[function]`s: all
arithmetic is in `Corner`, `Triangle` and `Tile`.

A tile is drawn by one invocation, so no two invocations write a pixel, and the order of the
triangles is that of its list. The appending pass fills the lists in any order, which is why they
are sorted (`Heap::sort`: in place, without memory, `n log n` in every case). A triangle is either in
lists of tiles or in lists of blocks, so a tile merges two sorted lists.

## Tiles and blocks

GPUs want small tiles: many invocations that do little each, whose neighbours write pixels that are
neighbours. With 4 by 4 pixels, 100,000 small triangles took a third of the time that they take with
16 by 16. But one invocation adds a triangle to all of its lists, and a triangle that covers a
picture of 1280 by 720 pixels reaches 57,600 such tiles, which took 27 milliseconds. So a triangle
that could reach more than 64 tiles (`Tile::FEW`) is added to blocks of 16 by 16 tiles instead, of
which there are 240. This took half a millisecond.

Processors work through a tile faster than through many lists, and get larger ones. The size of
tiles changes nothing in the picture.

## Decisions

### Edges are integers

Hardware moves vertices to a grid and computes edges with integers, because only then do three
edges that meet in a vertex meet in one point: floats that are rounded leave a pixel under such a
vertex drawn twice or not at all. So do we: 256 steps in a pixel, `a * column + b * row + c` in 64
bits, without any rounding. The bounds: a place is below 2^29 in size, so `a` and `b` are below
2^30 and `c` below 2^59; the middle of a pixel is below 2^24; the sum stays below 2^61.

The fill rule is folded into `c` (`Triangle::inset`): an edge that does not own the pixels on it
starts one step further in, and a pixel is inside where no edge is negative. The weights of a pixel
use the values before that step, so that they are never all zero.

### No clipping

A vertex behind the eye has no place on the screen. Clipping would make new vertices, and a second
triangle for some: more passes, and edges of neighbours that no longer agree. Instead, a vertex
that cannot lie on the grid (`Corner::exact` is 0) keeps its homogeneous coordinates, and an edge
that ends in one is the cross product of the two ends in floats, scaled by a power of two and cut
off to integers (`Corner::line`). After that such an edge is an integer edge like every other:
`Tile::draw` knows one kind.

What makes this right for neighbours: an edge depends on its two ends only, and the edge in the
other direction is the exact opposite in both forms (floats subtract and cut off the same in both
directions). So across every edge that two triangles share, exactly one of them draws a pixel on
it. An edge with one exact end takes its `c` from that end, so it passes through it exactly, and
the pixel under an exact vertex is right as well.

The depth is cut to 0..1 for each pixel, which is what the near plane is for.

Considered and not chosen: edges in floats throughout (no pixel under a vertex is safe), and
clipping in the setup pass (two triangles for some, and shared edges that disagree).

### Weights and depths come from the edges

The value of an edge at a pixel, divided by the area, is the weight of the corner across from it in
the plane of the screen. Times `1/w` of that corner, and divided by the sum of the three, it is the
weight in perspective. In homogeneous coordinates the same holds with the scale of each vertex in
the place of `1/w` (`Corner::scale`; any scale above zero describes the same vertex), which is why
exact vertices and others share all code after `Triangle::new`.

The depth is the sum of the edge values times the depths of the corners, over the area. For exact
triangles it is clamped to the depths of the corners: where it should lie anyway, but rounding of
the sum would otherwise give planes of one depth several depths (and holes at the far plane, where
a depth just above 1 is cut off).

Scales are powers of two wherever they are free (`Corner::new` for vertices off the grid,
`Triangle::unit` for the weights), so that no product leaves the range of floats or becomes too
small to be a normal number, whatever `w` is: GPUs take such numbers for zero.

### Nothing is divided with `/`

Quotients may differ in the last place between devices. A pixel's weights are divided by their
sum, and a triangle's depths by its area: with `/`, colours and depth tests would differ between
devices. `Portable::recip` is a reciprocal from operations that every device rounds alike (a line
as the first guess, three steps of Newton). `Portable::div` corrects its quotient once with the
exact rest (the product in two halves, as Dekker's), so that `z / w` is exactly 1 where `z` is
`w`.

### One number is read back

The lists need room for every pair of a triangle and a tile that it reaches. That number is known
on the device only. It is read where the lists could be too short, which is one synchronization
for a large draw; a draw that fits in any case (triangles times `Tile::FEW`, or times
the blocks if there are more of them) is not read at all.

Considered and not chosen: lists of a fixed size that drop what does not fit (wrong pictures), and
more than two levels of tiles, so that each triangle has at most four entries (no read, but each
tile has to merge the lists of all levels, and long thin triangles are tested in many tiles).

If the sum is above `Renderer::limit`, or could be above what 32 bits count, the triangles are
drawn in two halves, each with all passes after `Shade`. The order stays.

### Shaders are types

`Renderer::new` takes the shaders as generic parameters and keeps two closures that make the
`Invocation`s, so that the type of a renderer names no shader and can be a field. The kernels are
named by the types of the shaders (`Shade<(V, A, B, VS)>`), which is why a shader must be a
function or a closure without captures: the constructor refuses others when it is compiled.

`A` (what a vertex carries) cannot be inferred: a `#[function]` names only the value in kernels,
and several types could have the same one. If the derive macro tied each value back to its type,
`Renderer::new` would need no type parameters.

## Limits that are known

- A triangle with a vertex outside of the grid is tested against every block by `Triangle::bin`
  (its box is the whole picture), and its depths are right to about five digits only: its edges
  are cross products of floats.
- A draw whose triangles times 64, or times the blocks, are more than the lists hold reads one number
  back.
- `Scan::exclusive` makes a few small buffers in each draw.

## Tests

`tests/render.rs` has a rasterizer in plain Rust (`Canvas`: integers of 128 bits for edges, `f64`
for weights), written from the rules of the documentation, and compares pictures with it exactly.
For triangles behind the eye, `Eye::covers` computes with homogeneous coordinates in `f64`, and
leaves out pixels within a 20th of a pixel of an edge.

When the rules change, break them on purpose and see that tests fail. These mistakes were tried,
and each is found: the fill rule for level edges, no sorting of the lists, a box of pixels that
starts late, weights without perspective, edges of 12 bits, depths that are not clamped, edges
that pass their exact end by, depths of vertices by reciprocal, weights that are not scaled.
