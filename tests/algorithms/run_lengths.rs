//! Runs of equal bytes.

use super::*;

#[test]
fn run_lengths_across_word_and_block_edges() {
    Devices::each(|device| {
        for len in [1, 3, 4, 12, 15, 16, 17, 32, 68, 511, 32768, 65539] {
            for (offset, run) in [(0, 1), (0, 7), (1, 17), (0, 1024)] {
                let data: Vec<u8> = (0..len).map(|i| ((i / run) * 137) as u8).collect();
                let expected: Vec<_> = (0..len).step_by(run).map(|i| i as u32).collect();
                let n = expected.len();
                let bytes: Vec<_> = data.iter().step_by(run).copied().collect();
                let input = device.buffer::<u8>(len + offset).unwrap().slice(offset..);
                input.write(&data).unwrap();
                let starts = device.buffer::<u32>(n).unwrap();
                let values = device.buffer::<u8>(n).unwrap();
                let count = device.buffer::<u32>(1).unwrap();
                let output = device.buffer_from(&vec![99u8; len + 2]).unwrap();
                let mut commands = device.commands();
                RunLength::encode(&mut commands, &input, &starts, &values, &count).unwrap();
                RunLength::decode(&mut commands, &starts, &values, &output.slice(1..=len)).unwrap();
                commands.finish().submit().unwrap().wait().unwrap();
                assert_eq!(count.read().unwrap(), [n as u32], "length {len}, stride {run}");
                assert_eq!(starts.read().unwrap(), expected);
                assert_eq!(values.read().unwrap(), bytes);
                let out = output.read().unwrap();
                assert_eq!((out[0], out[len + 1]), (99, 99));
                assert_eq!(&out[1..=len], data);
            }
        }
    });
}

#[test]
fn run_lengths_report_capacity_and_reject_aliases() {
    Devices::each(|device| {
        let input = device.buffer_from(&[0u8, 255, 255, 0, 1, 2, 2, 1]).unwrap();
        let starts = device.buffer_from(&[100u32; 4]).unwrap();
        let values = device.buffer_from(&[42u8; 3]).unwrap();
        let count = device.buffer::<u32>(1).unwrap();
        let mut commands = device.commands();
        assert!(RunLength::encode(&mut commands, &input, &starts, &input, &count).is_err());
        assert!(RunLength::encode(&mut commands, &input, &starts, &values, &starts).is_err());
        assert!(RunLength::decode(&mut commands, &starts, &values, &input).is_err());
        assert!(RunLength::decode(&mut commands, &starts.slice(..3), &values, &values).is_err());
        RunLength::encode(&mut commands, &input, &starts, &values, &count).unwrap();
        commands.submit().unwrap().wait().unwrap();
        assert_eq!(count.read().unwrap(), [6]);
        assert_eq!(starts.read().unwrap(), [0, 1, 3, 100]);
        assert_eq!(values.read().unwrap(), [0, 255, 0]);
    });
}

#[test]
fn long_runs_continue_across_page_boundaries() {
    Devices::each(|device| {
        const END: usize = 4096 * 8 + 1;
        for offsets in [&[0u32][..], &[0, 4095, 4096, 4097, 8191, 12289, 32768], &[0, 7, 8, 9, 10, 32767]] {
            let bytes: Vec<_> = (0..offsets.len()).map(|i| i as u8 + 7).collect();
            let starts = device.buffer_from(offsets).unwrap();
            let values = device.buffer_from(&bytes).unwrap();
            let out = device.buffer_from(&[99u8; END + 2]).unwrap();
            let mut commands = device.commands();
            RunLength::decode(&mut commands, &starts, &values, &out.slice(1..=END)).unwrap();
            commands.submit().unwrap();
            let mut expected = vec![99u8; END + 2];
            let boundaries = offsets.iter().copied().skip(1).chain([END as u32]);
            for ((&start, end), byte) in offsets.iter().zip(boundaries).zip(bytes) {
                expected[1 + start as usize..=end as usize].fill(byte);
            }
            assert!(out.read().unwrap() == expected);
        }
    });
}
