//! Arrays, volumes and cubes.

use super::*;

#[kernel]
fn sample_shapes(
    layers: Texture2DArray,
    volume: Texture3D,
    cube: TextureCube,
    sampler: Sampler,
    toward: &[Float3],
    out: &mut [Float4],
) {
    let i = Global::id().x;
    let direction = toward[i];
    let layer = layers.sample_level(sampler, float2(0.5, 0.5), i, 0.0);
    let inside = volume.sample_level(sampler, float3(0.5, 0.5, (i as f32 + 0.5) / 6.0), 0.0);
    let face = cube.sample_level(sampler, direction, 0.0);
    let loaded = layers.load(uint2(1, 1), i, 0) - volume.load(uint3(1, 1, i), 0);
    out[i] = float4(layer.x, inside.x, face.x, loaded.x);
}

#[test]
fn arrays_volumes_and_cubes() {
    Devices::each(|device| {
        let flat = TextureDescriptor::new(TextureFormat::R16Float, 2, 2);
        let texels: Vec<f16> = (0..24).map(|i| f16::from_f32((i / 4) as f32)).collect();
        let bytes: &[u8] = bytemuck::cast_slice(&texels);
        let [layers, volume, cube] =
            [flat.array(6), flat.volume(6), flat.cube()].map(|descriptor| device.texture(descriptor).unwrap());
        for texture in [&layers, &volume, &cube] {
            texture.write(0, bytes).unwrap();
            assert_eq!(texture.read(0).unwrap(), bytes);
        }
        let toward =
            [[2.0, 0.1, 0.2], [-1.0, 0.3, -0.2], [0.1, 0.5, 0.2], [0.1, -5.0, 0.2], [0.1, 0.5, 1.2], [0.1, 0.5, -1.2]]
                .map(Vector);
        let toward = device.buffer_from(&toward).unwrap();
        let out = device.buffer::<Float4>(6).unwrap();
        let sampler = device.sampler(SamplerDescriptor::NEAREST).unwrap();
        device.run(sample_shapes(&layers, &volume, &cube, &sampler, &toward, &out), 6).unwrap();
        for (i, found) in out.read().unwrap().into_iter().enumerate() {
            let i = i as f32;
            assert_eq!(found.0, [i, i, i, 0.0]);
        }
    });
}

#[kernel]
fn load_volume(volume: Texture3D, #[constant] level: u32, out: &mut [Float4]) {
    let id = Global::id();
    let size = Global::size();
    out[(id.z * size.y + id.y) * size.x + id.x] = volume.load(id, level);
}

#[test]
fn levels_of_volumes_have_less_depth() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4).volume(4).all_levels();
        let volume = device.texture(descriptor).unwrap();
        volume.write(0, &[51; 64]).unwrap();
        volume.write(1, &[102; 8]).unwrap();
        volume.write(2, &[255; 1]).unwrap();
        for (level, value) in [(0, 0.2), (1, 0.4), (2, 1.0)] {
            let out = device.buffer::<Float4>(125).unwrap();
            device.run(load_volume(&volume, level, &out), [5, 5, 5]).unwrap();
            let size = 4 >> level;
            for (i, found) in (0u32..).zip(out.read().unwrap()) {
                let inside = [i % 5, i / 5 % 5, i / 25].iter().all(|v| *v < size);
                let expected = if inside { [value, 0.0, 0.0, 1.0] } else { [0.0; 4] };
                assert!(near(&found.0, &expected, 1e-6), "level {level}, {i}: {found:?}");
            }
        }
    });
}

#[kernel]
fn sample_cube(cube: TextureCube, sampler: Sampler, toward: &[Float3], out: &mut [Float4]) {
    let i = Global::id().x;
    out[i] = cube.sample_level(sampler, toward[i], 0.0);
}

#[test]
fn faces_of_a_cube_are_oriented_like_the_specification_says() {
    Devices::each(|device| {
        // Texels tell s and t.
        let size = 64u32;
        let texels: Vec<[f16; 4]> = (0..6 * size * size)
            .map(|i| {
                let place = |i: u32| (i as f32 + 0.5) / size as f32;
                [place(i % size), place(i / size % size), (i / size / size) as f32, 1.0].map(f16::from_f32)
            })
            .collect();
        let cube = device.texture(TextureDescriptor::new(TextureFormat::RGBA16Float, size, size).cube()).unwrap();
        cube.write(0, bytemuck::cast_slice(&texels)).unwrap();
        let (a, b) = (0.25f32, -0.5f32);
        // Major axis, then the direction for sc = a and tc = b.
        let toward =
            [[1.0, -b, -a], [-1.0, -b, a], [a, 1.0, b], [a, -1.0, -b], [a, -b, 1.0], [-a, -b, -1.0]].map(Vector);
        let toward = device.buffer_from(&toward).unwrap();
        let out = device.buffer::<Float4>(6).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(sample_cube(&cube, &sampler, &toward, &out), 6).unwrap();
        for (face, found) in out.read().unwrap().into_iter().enumerate() {
            let expected = [(a + 1.0) / 2.0, (b + 1.0) / 2.0, face as f32, 1.0];
            assert!(near(&found.0, &expected, 0.01), "{found:?}, not {expected:?}");
        }
    });
}

/// Filtering across the edges of a cube takes texels of both faces, so that a
/// smooth function of the direction stays smooth.
#[test]
fn cubes_have_no_seams() {
    Devices::each(|device| {
        const SIZE: u32 = 8;
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA32Float, SIZE, SIZE).cube();
        let cube = device.texture(descriptor).unwrap();
        // Each texel holds its own direction, as the specifications lay out
        // the faces.
        let mut texels = Vec::new();
        for face in 0..6 {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let s = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                    let t = (y as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                    let v = [[1., -t, -s], [-1., -t, s], [s, 1., t], [s, -1., -t], [s, -t, 1.], [-s, -t, -1.]][face];
                    texels.extend([v[0], v[1], v[2], 1.0f32]);
                }
            }
        }
        cube.write(0, bytemuck::cast_slice(&texels)).unwrap();
        // Along the edges, far enough from the corners, where three faces meet.
        let mut directions = Vec::new();
        for along in [-0.7f32, -0.3, 0.1, 0.6] {
            for (a, b) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                for nudge in [0.999f32, 1.001] {
                    directions.push(Vector([a, b * nudge, along]));
                    directions.push(Vector([a, along, b * nudge]));
                    directions.push(Vector([along, a, b * nudge]));
                }
            }
        }
        let from = device.buffer_from(&directions).unwrap();
        let out = device.buffer::<Float4>(directions.len()).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(sample_cube(&cube, &sampler, &from, &out), directions.len() as u32).unwrap();
        for (direction, found) in directions.iter().zip(out.read().unwrap()) {
            // Halfway between the texels of two faces, half a texel from each.
            for axis in 0..3 {
                let difference = (found.0[axis] - direction.0[axis]).abs();
                assert!(difference < 1.0 / SIZE as f32 + 0.01, "{direction:?}: {found:?}");
            }
        }
    });
}

/// Where three faces meet, there are three texels: their mean takes the place of a fourth
/// (Vulkan 1.4, "Cube Map Edge Handling").
#[test]
fn corners_of_a_cube_are_the_mean_of_three_faces() {
    Devices::each(|device| {
        // Hardware may choose something else.
        if device.backend().target().textures == TextureModel::Hardware {
            return;
        }
        let cube = device.texture(TextureDescriptor::new(TextureFormat::R32Float, 1, 1).cube()).unwrap();
        // +x, -x, +y, -y, +z, -z
        cube.write(0, bytemuck::cast_slice(&[1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0])).unwrap();
        let signs = [[1.0f32, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]];
        let directions = device.buffer_from(&signs.map(Vector)).unwrap();
        let out = device.buffer::<Float4>(4).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(sample_cube(&cube, &sampler, &directions, &out), 4).unwrap();
        for (found, expected) in out.read().unwrap().into_iter().zip([21.0f32, 22.0, 41.0, 42.0]) {
            assert!((found.0[0] - expected / 3.0).abs() < 1e-3, "{found:?}, not {expected} / 3");
        }
    });
}
