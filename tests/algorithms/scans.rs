//! Reductions and scans, against a loop over the numbers.

use super::*;

const OPERATIONS: [Operation; 4] = [Operation::Sum, Operation::Product, Operation::Min, Operation::Max];

fn combine(operation: Operation, a: u32, b: u32) -> u32 {
    match operation {
        Operation::Sum => a.wrapping_add(b),
        Operation::Product => a.wrapping_mul(b),
        Operation::Min => a.min(b),
        Operation::Max => a.max(b),
        _ => unreachable!("not in the list"),
    }
}

#[test]
fn reductions() {
    Devices::each(|device| {
        for length in LENGTHS {
            // Odd, so that products do not become zero.
            let numbers = Random::list(length, |n| n as u32 | 1);
            let input = device.buffer_from(&numbers).unwrap();
            let output = device.buffer::<u32>(OPERATIONS.len()).unwrap();
            let mut commands = device.commands();
            for (i, operation) in OPERATIONS.into_iter().enumerate() {
                Reduce::new(operation).record(&mut commands, &input, &output.slice(i..)).unwrap();
            }
            commands.submit().unwrap();
            let expected = OPERATIONS.map(|op| numbers.iter().copied().reduce(|a, b| combine(op, a, b)).unwrap());
            assert_eq!(output.read().unwrap(), expected, "{length}");
        }
    });
}

#[test]
fn reductions_of_floats() {
    Devices::each(|device| {
        let numbers = Random::list(100_000, |n| (n % 2001) as f32 / 8.0 - 125.0);
        let input = device.buffer_from(&numbers).unwrap();
        let output = device.buffer::<f32>(3).unwrap();
        let mut commands = device.commands();
        for (i, operation) in [Operation::Sum, Operation::Min, Operation::Max].into_iter().enumerate() {
            Reduce::new(operation).record(&mut commands, &input, &output.slice(i..)).unwrap();
        }
        commands.submit().unwrap();
        // Multiples of 1/8 this small are added without rounding.
        let expected = [
            numbers.iter().sum::<f32>(),
            numbers.iter().copied().fold(f32::INFINITY, f32::min),
            numbers.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        ];
        assert_eq!(output.read().unwrap(), expected);
    });
}

#[test]
fn scans() {
    Devices::each(|device| {
        for length in LENGTHS {
            let numbers = Random::list(length, |n| n as u32 | 1);
            let input = device.buffer_from(&numbers).unwrap();
            for operation in OPERATIONS {
                let output = device.buffer::<u32>(length).unwrap();
                let in_place = device.buffer_from(&numbers).unwrap();
                let mut commands = device.commands();
                Scan::inclusive(operation).record(&mut commands, &input, &output).unwrap();
                Scan::exclusive(operation).record(&mut commands, &in_place, &in_place).unwrap();
                commands.submit().unwrap();
                let mut running = operation.identity::<u32>();
                let mut exclusive = Vec::new();
                let mut inclusive = Vec::new();
                for number in &numbers {
                    exclusive.push(running);
                    running = combine(operation, running, *number);
                    inclusive.push(running);
                }
                assert!(output.read().unwrap() == inclusive, "{operation:?} of {length}");
                assert!(in_place.read().unwrap() == exclusive, "exclusive {operation:?} of {length}");
            }
        }
    });
}

/// Small numbers count, too, after a large one.
#[test]
fn sums_of_floats_are_precise() {
    Devices::each(|device| {
        const LARGE: f32 = 16_777_216.0;
        let numbers: Vec<f32> = (0..200_000).map(|i| if i == 0 { LARGE } else { 1.0 }).collect();
        let input = device.buffer_from(&numbers).unwrap();
        let output = device.buffer::<f32>(numbers.len()).unwrap();
        let mut commands = device.commands();
        Scan::inclusive(Operation::Sum).record(&mut commands, &input, &output).unwrap();
        commands.submit().unwrap();
        for (i, found) in output.read().unwrap().into_iter().enumerate() {
            let expected = LARGE as f64 + i as f64;
            assert!((found as f64 - expected).abs() <= expected * 1e-5, "{i}: {found}, not {expected}");
        }
        let mut commands = device.commands();
        Reduce::new(Operation::Sum).record(&mut commands, &input, &output).unwrap();
        commands.submit().unwrap();
        let (found, expected) = (output.read().unwrap()[0], LARGE as f64 + 199_999.0);
        assert!((found as f64 - expected).abs() <= expected * 1e-5, "{found}, not {expected}");
    });
}
