//! Sorts, against those of Rust.

use super::*;

#[test]
fn sorted_keys() {
    Devices::each(|device| {
        for length in LENGTHS {
            let mut numbers = Random::list(length, |n| n as u32);
            let keys = device.buffer_from(&numbers).unwrap();
            let mut commands = device.commands();
            Sort::ascending().record(&mut commands, &keys).unwrap();
            commands.submit().unwrap();
            numbers.sort();
            assert!(keys.read().unwrap() == numbers, "{length}");
        }
        let mut signed = Random::list(5000, |n| n as i16);
        let mut wide = Random::list(5000, |n| n as i64);
        let mut floats = Random::list(5000, |n| f32::from_bits(n as u32));
        floats.extend([0.0, -0.0, f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        let (a, b) = (device.buffer_from(&signed).unwrap(), device.buffer_from(&wide).unwrap());
        let c = device.buffer_from(&floats).unwrap();
        let mut commands = device.commands();
        Sort::ascending().record(&mut commands, &a).unwrap();
        Sort::descending().record(&mut commands, &b).unwrap();
        Sort::ascending().record(&mut commands, &c).unwrap();
        commands.submit().unwrap();
        signed.sort();
        wide.sort_by(|a, b| b.cmp(a));
        floats.sort_by(f32::total_cmp);
        assert!(a.read().unwrap() == signed);
        assert!(b.read().unwrap() == wide);
        let bits = |list: &[f32]| list.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(bits(&c.read().unwrap()) == bits(&floats));
    });
}

#[test]
fn sorted_pairs_keep_the_order_of_equal_keys() {
    Devices::each(|device| {
        for (length, sort) in [(10usize, Sort::ascending()), (70_000, Sort::ascending()), (70_000, Sort::descending())]
        {
            let numbers = Random::list(length, |n| (n % 100) as u8);
            let mut pairs: Vec<(u8, u64)> = numbers.iter().copied().zip(0..).collect();
            let keys = device.buffer_from(&numbers).unwrap();
            let values = device.buffer_from(&(0..length as u64).collect::<Vec<_>>()).unwrap();
            let mut commands = device.commands();
            sort.record_pairs(&mut commands, &keys, &values).unwrap();
            commands.submit().unwrap();
            pairs.sort_by(|a, b| if sort.descending { b.0.cmp(&a.0) } else { a.0.cmp(&b.0) });
            assert!(keys.read().unwrap().iter().eq(pairs.iter().map(|p| &p.0)));
            assert!(values.read().unwrap().iter().eq(pairs.iter().map(|p| &p.1)));
        }
    });
}

/// There is nothing to do for one element, but it still has to be of the device.
#[test]
fn single_keys_are_sorted() {
    Devices::each(|device| {
        let key = device.buffer_from(&[7u64]).unwrap();
        let mut commands = device.commands();
        Sort::ascending().record(&mut commands, &key).unwrap();
        assert!(commands.is_empty());
        let other = Devices::another(device);
        assert!(Sort::ascending().record(&mut other.commands(), &key).is_err());
        assert_eq!(key.read().unwrap(), [7]);
    });
}
