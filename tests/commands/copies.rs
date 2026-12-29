//! Copies between buffers, and between buffers and the host.

use super::*;

/// Copies of any bytes, right after a kernel and by themselves.
#[test]
fn copies_begin_and_end_at_any_byte() {
    Devices::each(|device| {
        const LENGTH: usize = 3_000_001;
        let values: Vec<u8> = (0..LENGTH).map(|i| (i * 7 % 251) as u8).collect();
        let from = device.buffer_from(&values).unwrap();
        let marks = device.buffer::<u32>(8).unwrap();
        for (start, to, length) in [(0, 0, LENGTH), (1, 0, 5), (3, 5, LENGTH - 100), (4, 8, 1_000_003), (2, 2, 4096)] {
            for after_kernel in [true, false] {
                let copy = device.buffer_from(&vec![255u8; LENGTH]).unwrap();
                let mut commands = device.commands();
                if after_kernel {
                    commands.dispatch(count(&marks), 8).unwrap();
                }
                commands.copy(&from.slice(start..start + length), &copy.slice(to..to + length)).unwrap();
                commands.submit().unwrap();
                let copy = copy.read().unwrap();
                assert!(copy[to..to + length] == values[start..start + length], "{start} {to} {length}");
                assert!(
                    copy[..to].iter().chain(&copy[to + length..]).all(|byte| *byte == 255),
                    "{start} {to} {length}"
                );
            }
        }
    });
}

/// The same for more than goes to a device or comes from it at a time.
#[test]
fn large_copies_are_whole() {
    Devices::each(|device| {
        const LENGTH: usize = (13 << 20) / size_of::<UInt3>() + 5;
        let shared = device.buffer::<UInt3>(LENGTH + 3).unwrap().slice(3..);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for round in 0..6 {
                    shared.write(&vec![UInt3::splat(round * 2 + 1); LENGTH]).unwrap();
                }
            });
            for round in 0..6 {
                shared.write(&vec![UInt3::splat(round * 2); LENGTH]).unwrap();
                let found = shared.read().unwrap();
                assert!(found.iter().all(|value| *value == found[0]), "a read saw two writes");
            }
        });
        let numbers: Vec<UInt3> = (0..LENGTH as u32).map(|i| UInt3::new(i, i ^ 0x5555, !i)).collect();
        shared.write(&numbers).unwrap();
        assert!(shared.read().unwrap() == numbers);
        // Only a part, and into memory that is there.
        let mut part = vec![UInt3::splat(0); LENGTH / 2];
        shared.slice(7..).read_into(&mut part).unwrap();
        assert!(part[..] == numbers[7..7 + LENGTH / 2]);
        assert!(shared.write(&vec![UInt3::splat(0); LENGTH + 1]).is_err());
    });
}

#[test]
fn mistakes_are_errors() {
    Devices::each(|device| {
        assert!(matches!(device.buffer::<f32>(0), Err(Error::Invalid(_))));
        let small = device.buffer::<f32>(4).unwrap();
        let large = device.buffer::<f32>(8).unwrap();
        assert!(device.commands().copy(&large, &small).is_err());
        assert!(device.commands().write(&small, &[0.0; 5]).is_err());
        assert!(device.commands().copy(&large.slice(..4), &large.slice(2..6)).is_err());
    });
}
