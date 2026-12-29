//! Kernels that are larger or deeper than a device can take.

use super::*;

#[kernel]
fn much_shared(#[constant] length: u32, out: &mut [u32]) {
    let shared = Group::shared::<u32>(length);
    let i = Global::id().x;
    shared[i * 1000] = i;
    out[i] = shared[i * 1000];
}

#[kernel]
fn much_private(#[constant] length: u32, out: &mut [u32]) {
    let i = Global::id().x;
    let array = View::<u32>::private(length);
    array[i * 1000] = i;
    out[i] = array[i * 1000];
}

#[kernel(workgroup = [x, y, z])]
fn much_work(#[constant] x: u32, #[constant] y: u32, #[constant] z: u32, out: &mut [u32]) {
    out[Local::index()] = 1;
}

#[test]
fn too_much_memory_is_refused() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(64).unwrap();
        for length in [0x4000_0001, u32::MAX, 1 << 28, 0] {
            assert!(device.run(much_shared(length, &out), 64).is_err(), "{length}");
            assert!(device.run(much_private(length, &out), 64).is_err(), "{length}");
        }
        for [x, y, z] in [[1 << 22, 1 << 21, 1 << 21], [0, 1, 1], [1 << 16, 1 << 16, 1]] {
            assert!(device.run(much_work(x, y, z, &out), Dispatch::Groups([1; 3])).is_err());
        }
    });
}

#[kernel(workgroup = 4)]
fn shares_bools(#[constant] length: u32, out: &mut [u32]) {
    let shared = Group::shared::<bool>(length);
    let i = Global::id().x;
    shared[i] = true;
    Group::barrier();
    out[i] = shared[i] as u32;
}

/// Vulkan counts a `bool` in shared memory as four bytes.
#[test]
fn shared_bools_have_the_size_that_the_device_gives_them() {
    Devices::each(|device| {
        let (out, most) = (device.buffer::<u32>(4).unwrap(), device.info().max_shared_memory);
        let size = if device.info().backend == BackendKind::Vulkan { 4 } else { 1 };
        device.run(shares_bools(most / size, &out), 4).unwrap();
        assert_eq!(out.read().unwrap(), [1; 4]);
        assert!(device.run(shares_bools(most / size + 16, &out), 4).is_err());
    });
}

/// Every step through a kernel is recursive, so its depth has a limit that a
/// thread's stack has room for.
#[test]
fn kernels_can_only_be_so_deep() {
    fn nest(depth: u32) {
        let out = View::<u32>::parameter(Access::ReadWrite);
        fn inner(out: View<u32>, depth: u32) {
            match depth {
                0 => out.at(0u32).set(1),
                depth => Flow::if_then(out.at(depth).get().compare(CompareOp::Eq, 0), || inner(out, depth - 1)),
            }
        }
        inner(out, depth);
    }
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 1]).unwrap();
        // (Some blocks are the test's own.)
        let most = device.backend().target().deepest - 10;
        for (depth, location, works) in [(most, "shallow", true), (5000, "deep", false)] {
            let mut invocation = Invocation::new(Stage::Compute, "nested", location);
            invocation.buffer(&out, Access::ReadWrite);
            invocation.body(move || nest(depth));
            // Describing a kernel of any depth is the test's own recursion. One that is not too deep
            // has to do with the stack that Rust gives to threads.
            let thread = std::thread::Builder::new().stack_size(if works { 2 << 20 } else { 64 << 20 });
            let device = device.clone();
            let result = thread.spawn(move || device.run(invocation, 1).map(|_| ())).unwrap().join().unwrap();
            assert_eq!(result.is_ok(), works, "{depth}");
        }
        assert_eq!(out.read().unwrap(), [1]);
    });
}
