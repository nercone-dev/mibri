//! The luma of pictures, and colours over others.

use super::*;
use mibri::algorithm::over_opaque;
use mibri::prelude::*;

#[test]
fn luma_respects_channel_order_alpha_and_row_padding() {
    use PixelOrder::*;
    Devices::each(|device| {
        const WIDTH: usize = 67;
        const HEIGHT: usize = 5;
        for (order, channels, red, blue) in [(RGB, 3, 0, 2), (BGR, 3, 2, 0), (RGBA, 4, 0, 2), (BGRA, 4, 2, 0)] {
            for (offset, extra) in [(0, 0), (0, 4), (1, 0), (0, 3)] {
                let dst = WIDTH + extra;
                let src = WIDTH * channels + extra;
                // Deliberately no padding after the last input row.
                let size = offset + src * HEIGHT - extra;
                let data = Random::list(size, |v| v as u8);
                let input = device.buffer_from(&data).unwrap().slice(offset..);
                for blend in [false, true] {
                    let mut expected = vec![123; HEIGHT * dst + 2];
                    let output = device.buffer_from(&expected).unwrap();
                    let mut luma = Luma::new(WIDTH as u32, HEIGHT as u32, order).strides(src as u32, dst as u32);
                    if blend {
                        luma = luma.over_white();
                    }
                    let mut commands = device.commands();
                    luma.record(&mut commands, &input, &output.slice(1..)).unwrap();
                    commands.submit().unwrap();
                    for y in 0..HEIGHT {
                        for x in 0..WIDTH {
                            let i = offset + y * src + x * channels;
                            let value = |channel: usize| {
                                let color = data[i + channel] as u32;
                                if blend && channels == 4 {
                                    255 - ((255 - color) * data[i + 3] as u32 + 127) / 255
                                } else {
                                    color
                                }
                            };
                            let sum = 299 * value(red) + 587 * value(1) + 114 * value(blue);
                            expected[1 + y * dst + x] = ((sum + 500) / 1000) as u8;
                        }
                    }
                    assert_eq!(output.read().unwrap(), expected, "{luma:?}, offset {offset}");
                }
            }
        }
    });
}

#[test]
fn luma_checks_both_footprints_before_recording() {
    Devices::each(|device| {
        let input = device.buffer::<u8>(24).unwrap();
        let output = device.buffer::<u8>(6).unwrap();
        let mut commands = device.commands();
        let image = Luma::new(3, 2, PixelOrder::RGBA);
        for invalid in [
            image.strides(11, 3),
            image.strides(12, 2),
            image.strides(12, u32::MAX),
            image.strides(u32::MAX, 3),
            Luma::new(u32::MAX, 2, PixelOrder::RGB),
            Luma::new(0, 2, PixelOrder::RGB),
            Luma::new(3, 0, PixelOrder::RGBA),
        ] {
            assert!(invalid.record(&mut commands, &input, &output).is_err());
        }
        assert!(image.record(&mut commands, &input.slice(1..), &output).is_err());
        assert!(image.record(&mut commands, &input, &output.slice(..5)).is_err());
        assert!(image.record(&mut commands, &input, &input.slice(18..)).is_err());
        assert!(commands.is_empty());
    });
}

#[test]
fn aligned_luma_agrees_with_unaligned_rows() {
    Devices::each(|device| {
        // Four pixels per word, with a partial final workgroup.
        let data = Random::list(4 * 4 * 259, |x| x as u8);
        let input = device.buffer_from(&data).unwrap();
        let packed = device.buffer::<u8>(data.len() / 4).unwrap();
        let separate = device.buffer::<u8>(packed.len() + 1).unwrap().slice(1..);
        for order in [PixelOrder::RGBA, PixelOrder::BGRA] {
            let luma = Luma::new(4 * 37, 7, order);
            for op in [luma, luma.over_white()] {
                let mut commands = device.commands();
                op.record(&mut commands, &input, &packed).unwrap();
                op.record(&mut commands, &input, &separate).unwrap();
                commands.submit().unwrap();
                assert_eq!(packed.read().unwrap(), separate.read().unwrap());
            }
        }
    });
}

#[test]
fn packed_compositing_rounds_each_channel_separately() {
    #[kernel]
    fn composite(front: &[u32], back: &[u32], out: &mut [u32]) {
        let i = Global::id().x;
        out[i] = over_opaque(front[i], back[i]);
    }

    Devices::each(|device| {
        // All (alpha, first channel) pairs. Other channels span both
        // sides of the rounding threshold, with an arbitrary back alpha.
        let front = (0..65536u32).map(|i| ((i >> 8) << 24) | (((i & 255) * 0x010101) ^ 0x00ff00)).collect::<Vec<_>>();
        let back = Random::list(front.len(), |x| x as u32);
        let a = device.buffer_from(&front).unwrap();
        let b = device.buffer_from(&back).unwrap();
        let out = device.buffer::<u32>(front.len()).unwrap();
        device.run(composite(&a, &b, &out), front.len() as u32).unwrap();
        for ((front, back), actual) in front.into_iter().zip(back).zip(out.read().unwrap()) {
            let alpha = front >> 24;
            let mut expected = 0xff000000;
            for shift in [0, 8, 16] {
                let (x, y) = ((front >> shift) & 255, (back >> shift) & 255);
                expected |= ((x * alpha + y * (255 - alpha) + 127) / 255) << shift;
            }
            assert_eq!(actual, expected);
        }
    });
}
