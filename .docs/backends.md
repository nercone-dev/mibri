# Backends

What all backends have in common, and how to add one. Each has a page of its own:
[CPU](backends/cpu.md), [Metal](backends/metal.md), [Vulkan](backends/vulkan.md), [CUDA and
HIP](backends/stream.md).

## What a backend does

A backend implements the traits of `src/backend.rs`. `Backend` is the device. It makes the objects
that programs hold: memory (`Allocation`), compiled kernels (`Program`), textures, samplers,
surfaces and queues (`QueueObject`).

A queue gets its work as a list of `Command`s, with `Command::Barrier` where one has to wait for
another. All ranges and sizes were checked before. Submissions are numbered, and a `Fence` is such a
number.

Backends hold these rules in the same way:

- A failure of the work that a submission waits for does not end it: a fence is for the order. Who
  reads what should have been written gets to know (`Losses`, in
  [decisions.md](decisions.md#failures-stay-where-they-belong)).
- Work that a driver cannot tell about counts as running. Taking it for finished would free memory
  that the device still uses.
- What a driver reports as lost stays lost for everybody, at once.

## Arguments

The argument block starts with 32 bytes, the header: the size of the dispatch or of the target,
whether the device reads it from memory, and the workgroup that this part of the dispatch starts
with (`Kernel::HEADER`). The parameters follow, each at a multiple of its alignment. A buffer is
`{ address: u64, length: u32, padding: u32 }`.

`backend::Arguments` holds the block in whole words of 16 bytes, so that its address suits every
scalar. Backends borrow it as bytes: the CPU for the whole dispatch, CUDA and HIP for the call that
starts it.

## Dispatches

A device starts only so many workgroups at once (`Target::max_groups`). `Commands` splits larger
dispatches and passes on where each part starts. Vulkan's `vkCmdDispatchBase` cannot do this: its
base has to keep to the same limit. The counts of an indirect dispatch are held to the limit by a
small kernel (`Commands::limited`), as nobody else would check them.

### Small workgroups on GPUs

A GPU gives a workgroup at least one subgroup. `#[kernel(workgroup = 1)]` is natural for work that
is one long loop, but only one lane of 32 works then. `ir::Gatherer` counts the invocations of such
kernels through and starts them in workgroups of 64. Each computes from its number where it would
have been, so that `Global::id`, `Group::id` and `Local::id` stay the same. A search for motion in a
picture went from 7.4 to 0.3 ms on an M5.

This is done for workgroups of fewer than 32 invocations that have no barrier, shared memory or
subgroup operations. With `Dispatch::Indirect` the number of workgroups would have to be changed in
memory, so these run as they are written, and a kernel may be compiled in both ways. A build script
cannot know how the program will start a kernel, so it compiles both at once
(`Backend::is_recorded`).

## Adding a backend

1. Add a variant to `BackendKind`, and a feature to `Cargo.toml`.
2. Describe the device in an `ir::Target`: subgroup size, types, textures, tiles, limits.
3. Write a translator in `compile`, or use one that exists, and name what it gives in
   `precompile::Format`.
4. Implement the traits, and add the backend to `Backends` (`backend/list.rs`).
5. Run the tests with `MIBRI_BACKEND` set to it. They have no other list of backends.
