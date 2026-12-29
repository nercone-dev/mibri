//! Copies of levels and of parts of them.

use super::*;

/// The bytes of a region in a packed level, and the same region alone.
fn each_row(descriptor: &TextureDescriptor, region: &TextureRegion, mut row: impl FnMut(usize, usize, usize)) {
    let texel = descriptor.format.size() as usize;
    let [width, height, _] = descriptor.extent(region.level).map(|size| size as usize);
    let ([x, y, z], [w, h, d]) = (region.origin.map(|n| n as usize), region.size.map(|n| n as usize));
    for (k, j) in (0..d).flat_map(|k| (0..h).map(move |j| (k, j))) {
        row((((z + k) * height + y + j) * width + x) * texel, (k * h + j) * w * texel, w * texel);
    }
}

#[test]
fn parts_of_levels_are_copied() {
    Devices::each(|device| {
        let cube = TextureFormat::RGBA8Unorm;
        let shapes = TextureFormat::ALL.map(|format| TextureDescriptor::new(format, 37, 21).levels(2));
        let shapes = shapes.into_iter().chain([
            TextureDescriptor::new(TextureFormat::R8Unorm, 13, 9).array(5),
            TextureDescriptor::new(TextureFormat::RG16Float, 13, 9).volume(6).levels(2),
            TextureDescriptor::new(cube, 16, 16).cube(),
        ]);
        for shape in shapes {
            let texture = device.texture(shape).unwrap();
            for level in 0..shape.levels {
                let [width, height, depth] = shape.extent(level);
                let mut expected = Reference::bytes(shape.format, (width * height * depth) as usize);
                texture.write(level, &expected).unwrap();
                let last = depth - 1;
                let regions = [
                    TextureRegion::new(width / 3, height / 4, width / 2, height / 2),
                    TextureRegion::new(width - 1, height - 1, 1, 1).layers(last, 1),
                    TextureRegion::new(0, 1, width, height - 1).layers(last / 2, depth - last / 2),
                    TextureRegion::new(1, 0, width - 1, height).layers(0, depth),
                    TextureRegion::new(0, 0, width, height).layers(last, 1),
                ];
                for region in regions.map(|region| region.level(level)) {
                    let texels: u32 = region.size.iter().product();
                    // Other texels than those that are there.
                    let mut new = Reference::bytes(shape.format, texels as usize + 7);
                    new.drain(..7 * shape.format.size() as usize);
                    texture.write(region, &new).unwrap();
                    each_row(&shape, &region, |to, from, size| {
                        expected[to..to + size].copy_from_slice(&new[from..from + size]);
                    });
                    assert_eq!(texture.read(region).unwrap(), new, "{shape:?} {region:?}");
                    assert_eq!(texture.read(level).unwrap(), expected, "{shape:?} {region:?}");
                }
            }
        }
    });
}

#[test]
fn regions_are_copied_in_order_with_other_commands() {
    Devices::each(|device| {
        let shape = TextureDescriptor::new(TextureFormat::R8Unorm, 64, 64);
        let texture = device.texture(shape).unwrap();
        let from = device.buffer_from(&[[1u8; 64], [2; 64], [3; 64]].concat()).unwrap();
        let to = device.buffer_from(&[9u8; 96]).unwrap();
        let mut commands = device.commands();
        commands
            .copy_buffer_to_texture(&from.slice(..64), &texture, TextureRegion::new(8, 8, 8, 8))
            .unwrap()
            .copy_buffer_to_texture(&from.slice(64..128), &texture, TextureRegion::new(12, 12, 8, 8))
            .unwrap()
            .copy_texture_to_buffer(&texture, TextureRegion::new(8, 8, 8, 8), &to.slice(16..80))
            .unwrap()
            .copy_buffer_to_texture(&from.slice(128..), &texture, TextureRegion::new(8, 8, 8, 8))
            .unwrap();
        commands.submit().unwrap();
        let found = to.read().unwrap();
        for (i, texel) in found.into_iter().enumerate() {
            let inside = (16..80).contains(&i).then(|| i - 16);
            let expected = inside.map_or(9, |i| if i % 8 >= 4 && i / 8 >= 4 { 2 } else { 1 });
            assert_eq!(texel, expected, "{i}");
        }
        assert_eq!(texture.read(TextureRegion::new(15, 15, 2, 2)).unwrap(), [3, 2, 2, 2]);
    });
}

/// Queues can fill different levels of a new texture in any order.
#[test]
fn queues_share_a_new_texture() {
    Devices::each(|device| {
        for round in 0..20u8 {
            let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 64, 64).levels(2);
            let texture = device.texture(descriptor).unwrap();
            let queues = [(); 2].map(|()| device.queue(QueueKind::Compute).unwrap());
            let contents = [vec![round; 64 * 64 * 4], vec![round + 100; 32 * 32 * 4]];
            let fences: Vec<_> = (0u32..)
                .zip(queues.iter().zip(&contents))
                .map(|(level, (queue, texels))| {
                    let mut commands = queue.commands();
                    commands.write_texture(&texture, level, texels).unwrap();
                    commands.submit().unwrap()
                })
                .collect();
            fences.iter().for_each(|fence| fence.wait().unwrap());
            for (level, texels) in (0u32..).zip(&contents) {
                assert!(texture.read(level).unwrap() == *texels, "level {level}");
            }
            // One that nobody uses can go at once.
            drop(device.texture(descriptor).unwrap());
        }
    });
}
