//! What a kernel is given has to be what it takes, and of its device.

use super::*;

#[kernel]
fn sample(texture: Texture2D, sampler: Sampler, out: &mut [Float4]) {
    out[0] = texture.sample_level(sampler, float2(0.5, 0.5), 0.0);
}

#[test]
fn resources_of_other_devices_are_refused() {
    Devices::each(|device| {
        let stranger = Devices::another(device);
        let texture =
            |device: &Device| device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
        let sampler = |device: &Device| device.sampler(SamplerDescriptor::NEAREST).unwrap();
        let out = device.buffer::<Float4>(1).unwrap();
        assert!(device.run(sample(&texture(device), &sampler(device), &out), 1).is_ok());
        assert!(device.run(sample(&texture(device), &sampler(&stranger), &out), 1).is_err());
        assert!(device.run(sample(&texture(&stranger), &sampler(device), &out), 1).is_err());
        let marks = device.buffer::<u32>(64).unwrap();
        let size = stranger.buffer_from(&[1u32, 1, 1]).unwrap();
        assert!(device.commands().dispatch(mark(&marks), Dispatch::Indirect(size)).is_err());
        assert!(device.run(mark(&stranger.buffer::<u32>(64).unwrap()), 64).is_err());
    });
}

/// An invocation whose arguments are not what its body takes.
fn mismatched(argument: impl Fn(&mut Invocation), body: impl Fn() + Send + Sync + 'static) -> Invocation {
    let mut invocation = Invocation::new(Stage::Compute, "mismatched", "tests/safety/arguments.rs");
    argument(&mut invocation);
    invocation.body(body);
    invocation
}

#[test]
fn arguments_have_to_fit_the_body() {
    Devices::each(|device| {
        let bytes = device.buffer::<u8>(16).unwrap();
        let write = |access: Access| {
            move || {
                let view = View::<UInt4>::parameter(access);
                if access == Access::ReadWrite {
                    view.at(0u32).set(UInt4::splat(7));
                }
            }
        };
        let give = |invocation: &mut Invocation| invocation.buffer(&bytes, Access::ReadWrite);
        assert!(device.run(mismatched(give, write(Access::ReadWrite)), 1).is_err());
        let words: Buffer<UInt4> = bytes.cast().unwrap();
        let read = |invocation: &mut Invocation| invocation.buffer(&words, Access::Read);
        assert!(device.run(mismatched(read, write(Access::ReadWrite)), 1).is_err());
        let numbers = |invocation: &mut Invocation| {
            invocation.data(&0x1234u64);
            invocation.data(&1u32);
            invocation.data(&0u32);
        };
        assert!(device.run(mismatched(numbers, write(Access::ReadWrite)), 1).is_err());
        let right = |invocation: &mut Invocation| invocation.buffer(&words, Access::ReadWrite);
        assert!(device.run(mismatched(right, write(Access::ReadWrite)), 1).is_ok());
        assert_eq!(words.read().unwrap(), [UInt4::splat(7)]);
    });
}

/// Elements of the same size can need another alignment.
#[test]
fn arguments_have_to_be_aligned_for_the_body() {
    Devices::each(|device| {
        let bytes = device.buffer::<u8>(20).unwrap();
        let unaligned: Buffer<Vector<u8, 4>> = bytes.slice(1..17).cast().unwrap();
        let give = |invocation: &mut Invocation| invocation.buffer(&unaligned, Access::Read);
        let take = || {
            let _ = View::<u32>::parameter(Access::Read).at(0u32).get();
        };
        assert!(device.run(mismatched(give, take), 1).is_err());
    });
}

/// More aligned for the host than any device needs.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
struct Wide {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

/// Buffers hold what they are asked to, wherever that lies for the host.
#[test]
fn elements_need_not_be_aligned_for_the_host() {
    Devices::each(|device| {
        let numbers: Vec<f32> = (0..16).map(|i| i as f32).collect();
        for location in [MemoryLocation::Device, MemoryLocation::HostRead, MemoryLocation::HostWrite] {
            let buffer = device.buffer_in::<f32>(16, location).unwrap();
            buffer.write(&numbers).unwrap();
            let wide = buffer.slice(1..9).cast::<Wide>().unwrap();
            let expected = [Wide { x: 1.0, y: 2.0, z: 3.0, w: 4.0 }, Wide { x: 5.0, y: 6.0, z: 7.0, w: 8.0 }];
            assert_eq!(wide.read().unwrap(), expected);
            wide.write(&[expected[1]]).unwrap();
            assert_eq!(buffer.read().unwrap()[..6], [0.0, 5.0, 6.0, 7.0, 8.0, 5.0]);
        }
    });
}

struct Text(&'static str);

impl std::fmt::Debug for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Constants whose texts give the same when they are put together are not the same.
#[test]
fn constants_are_told_apart() {
    let key = |constants: [&'static str; 2]| {
        let mut invocation = Invocation::new(Stage::Compute, "constants", "tests/safety/arguments.rs constants");
        constants.into_iter().for_each(|text| invocation.constant(&Text(text)));
        format!("{invocation:?}")
    };
    assert_eq!(key(["1", "2"]), key(["1", "2"]));
    assert_ne!(key(["1;2", "3"]), key(["1", "2;3"]));
    assert_ne!(key(["1;1;2", "3"]), key(["1", "2;1;3"]));
}
