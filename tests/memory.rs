//! How much memory there is, how it goes back, and what is kept in files.

mod common;

use common::Devices;
use mibri::prelude::*;
use mibri::{BackendKind, DeviceKind, DeviceOptions, FileCache, MemoryStatus};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// A directory that is gone at the end.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mibri-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Self(path)
    }

    fn files(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.0).unwrap().map(|entry| entry.unwrap().path()).collect()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_host_tells_its_memory() {
    let Some(status) = MemoryStatus::of_host() else { return };
    assert!(status.total >= 256 << 20 && status.available > 0 && status.available <= status.total, "{status:?}");
    // Memory in use is not available.
    let held = vec![1u8; 128 << 20];
    let now = MemoryStatus::of_host().unwrap();
    assert_eq!(now.total, status.total);
    assert!(now.available + held.len() as u64 <= now.total, "{now:?}");
}

/// Memory taken of a graphics card is missing from what is left, whatever the
/// size of the buffers it is taken in, and is back when they are gone.
#[test]
fn what_is_left_of_a_device_follows_its_buffers() {
    const SIZE: usize = 48 << 20;
    const COUNT: usize = 10;
    for device in Devices::all() {
        let status = device.memory().unwrap();
        assert!(status.available <= status.total && status.total > 0, "{status:?}");
        if device.info().kind != DeviceKind::Discrete {
            continue;
        }
        let options = DeviceOptions { memory_block: 16 << 20, ..DeviceOptions::default() };
        let device = Device::open(device.info(), options).unwrap();
        let left = || device.memory().unwrap().available as i64;
        let before = left();
        // (Other programs may take or give a little meanwhile, and a driver a
        // moment to clear what it got back.)
        let expect_missing = |bytes: usize| {
            let start = Instant::now();
            loop {
                let missing = before - left();
                if (missing - bytes as i64).abs() < 2 * SIZE as i64 {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(2), "{missing} bytes are missing, not {bytes}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let mut buffers: Vec<Buffer<u8>> = (0..COUNT).map(|_| device.buffer(SIZE).unwrap()).collect();
        for buffer in &buffers {
            let mut commands = device.commands();
            commands.clear(buffer).unwrap();
            commands.submit().unwrap();
        }
        device.wait().unwrap();
        expect_missing(COUNT * SIZE);
        // Every second one: nothing holds on to the room between the others.
        let mut keep = false;
        buffers.retain(|_| {
            keep = !keep;
            keep
        });
        expect_missing(COUNT / 2 * SIZE);
        drop(buffers);
        expect_missing(0);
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
