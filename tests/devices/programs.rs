//! Compiled kernels that are kept, in memory and in files.

use super::*;
use std::path::PathBuf;

#[kernel]
fn plus(#[constant] amount: u32, out: &mut [u32]) {
    out[Global::id().x] += amount;
}

/// Kernels that were let go are compiled again.
#[test]
fn few_kernels_are_enough() {
    Devices::each(|device| {
        // HIP takes long for each.
        let count = if device.info().backend == BackendKind::HIP { 3 } else { 12 };
        let device = Device::open(device.info(), DeviceOptions { kept_programs: 2, ..DeviceOptions::default() });
        let device = device.unwrap();
        let out = device.buffer_from(&[0u32; 4]).unwrap();
        for _ in 0..2 {
            for amount in 0..count {
                device.run(plus(amount, &out), 4).unwrap();
            }
        }
        assert_eq!(out.read().unwrap(), [count * (count - 1); 4]);
    });
}

#[kernel]
fn count_from(first: u32, out: &mut [u32]) {
    out[Global::id().x] = first + Global::id().x;
}

/// A kernel that was kept is the same kernel, also when what was kept is
/// damaged.
#[test]
fn kept_kernels_give_the_same_results() {
    for device in Devices::all() {
        let directory = Directory::new("programs");
        let cache = FileCache::open(&directory.0).unwrap();
        let options = DeviceOptions { program_cache: Some(cache), ..DeviceOptions::default() };
        for round in 0..3 {
            let device = Device::open(device.info(), options.clone()).unwrap();
            let out = device.buffer::<u32>(100).unwrap();
            device.run(count_from(round, &out), 100).unwrap();
            assert_eq!(out.read().unwrap(), (round..round + 100).collect::<Vec<_>>());
            device.wait().unwrap();
            if device.info().backend == BackendKind::HIP {
                assert_eq!(directory.files().len(), 1);
            }
            for file in directory.files().iter().filter(|_| round == 1) {
                let whole = std::fs::read(file).unwrap();
                std::fs::write(file, &whole[..whole.len() / 2]).unwrap();
            }
        }
    }
}

#[test]
fn a_file_cache_gives_back_what_it_was_given_or_nothing() {
    let directory = Directory::new("cache");
    let cache = FileCache::open(&directory.0).unwrap();
    assert_eq!(cache.get(b"key"), None);
    cache.put(b"key", b"value").unwrap();
    cache.put(b"empty", b"").unwrap();
    cache.put(b"", b"no key").unwrap();
    assert_eq!(cache.get(b"key").as_deref(), Some(&b"value"[..]));
    assert_eq!(cache.get(b"empty").as_deref(), Some(&b""[..]));
    assert_eq!(cache.get(b"").as_deref(), Some(&b"no key"[..]));
    assert_eq!(cache.get(b"ke"), None);
    cache.put(b"key", b"another").unwrap();
    assert_eq!(FileCache::open(&directory.0).unwrap().get(b"key").as_deref(), Some(&b"another"[..]));
    assert_eq!(directory.files().len(), 3);

    // Whatever happens to a file, its contents are right or missing.
    let file = directory.files().into_iter().find(|f| std::fs::read(f).unwrap().windows(7).any(|w| w == b"another"));
    let file = file.unwrap();
    let whole = std::fs::read(&file).unwrap();
    for end in 0..whole.len() {
        std::fs::write(&file, &whole[..end]).unwrap();
        assert_eq!(cache.get(b"key"), None, "{end} bytes");
    }
    for i in 0..whole.len() {
        let mut broken = whole.clone();
        broken[i] ^= 0x40;
        std::fs::write(&file, &broken).unwrap();
        assert_eq!(cache.get(b"key"), None, "byte {i}");
    }
    // The file of another key in its place.
    for other in directory.files().iter().filter(|other| **other != file) {
        std::fs::copy(other, &file).unwrap();
        assert_eq!(cache.get(b"key"), None);
    }
    cache.put(b"key", b"value").unwrap();
    assert_eq!(cache.get(b"key").as_deref(), Some(&b"value"[..]));
}

/// Another process may be writing a file of the name this one would take.
#[test]
fn a_file_cache_leaves_the_unfinished_files_of_others() {
    let directory = Directory::new("shared-cache");
    let cache = FileCache::open(&directory.0).unwrap();
    cache.put(b"key", b"value").unwrap();
    let place = directory.files().remove(0);
    let others: Vec<PathBuf> = (0..50).map(|i| place.with_extension(format!("{}-{i}", std::process::id()))).collect();
    others.iter().for_each(|other| std::fs::write(other, b"half").unwrap());
    cache.put(b"key", b"another").unwrap();
    assert_eq!(cache.get(b"key").as_deref(), Some(&b"another"[..]));
    assert!(others.iter().all(|other| std::fs::read(other).unwrap() == b"half"));
}

#[test]
fn a_directory_that_cannot_be_made_is_an_error() {
    let directory = Directory::new("not-a-directory");
    std::fs::write(&directory.0, b"a file").unwrap();
    assert!(FileCache::open(&directory.0).is_err());
    std::fs::remove_file(&directory.0).unwrap();
}

#[kernel]
fn scrambled(#[constant] seed: u32, out: &mut [u32]) {
    let i = Global::id().x;
    let mut value = i;
    #[unroll]
    for round in 0..seed % 13 + 1 {
        value = value * 31 + round + seed;
    }
    out[i] = value;
}

/// Code that is gone is never run in place of new code, however many threads make and drop some.
/// (Only processors run code from memory of Mibri's.)
#[test]
fn kernels_can_come_and_go_on_many_threads() {
    let info = Device::list_of(BackendKind::CPU).into_iter().next();
    let Some(info) = info.filter(|_| Processor::has_jit()) else { return };
    // With no more than one kernel each, nearly every one is dropped at once.
    let engines = Engines::only(Engine::JIT);
    let options = DeviceOptions { engines, threads: Some(1), kept_programs: 1, ..DeviceOptions::default() };
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let (info, options) = (&info, &options);
            scope.spawn(move || {
                for round in 0..200 {
                    let device = Device::open(info, options.clone()).unwrap();
                    let out = device.buffer::<u32>(100).unwrap();
                    for seed in (0..5).map(|kernel| thread * 100_000 + round * 5 + kernel) {
                        device.run(scrambled(seed, &out), 100).unwrap();
                        let after = |i: u32| {
                            (0..seed % 13 + 1)
                                .fold(i, |value, round| value.wrapping_mul(31).wrapping_add(round).wrapping_add(seed))
                        };
                        assert_eq!(out.read().unwrap(), (0..100).map(after).collect::<Vec<_>>(), "seed {seed}");
                    }
                }
            });
        }
    });
}
