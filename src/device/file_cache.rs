//! Compiled kernels in files.

use crate::error::{Error, Result};
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Results kept in files of a directory, each under the bytes it was made of.
///
/// An entry is given back only for exactly the same bytes, and only when it is
/// whole: what other programs or a crash left there is no more than missing.
/// Several processes can use a directory at the same time. Nothing is ever
/// removed; deleting files, or the directory, is always safe.
///
/// This finds damage, not malice: whoever can write to the directory chooses
/// what is given back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCache {
    directory: PathBuf,
}

impl FileCache {
    /// The first bytes of a file. The digit changes with the format.
    const MAGIC: [u8; 8] = *b"MIBRI\0\0\x01";

    /// Makes the directory if it is not there.
    pub fn open(directory: impl Into<PathBuf>) -> Result<Self> {
        let directory = directory.into();
        std::fs::create_dir_all(&directory)
            .map_err(|error| Error::File(format!("the directory {}: {error}", directory.display())))?;
        Ok(Self { directory })
    }

    /// Where the files are.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// FNV-1a over 128 bits. It names files and finds damage; what is in a
    /// file is compared in full.
    fn hash(parts: &[&[u8]]) -> u128 {
        const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013B;
        const START: u128 = 0x6C62_272E_07BB_0142_62B8_2175_6295_C58D;
        let bytes = parts.iter().flat_map(|part| part.iter());
        bytes.fold(START, |hash, byte| (hash ^ *byte as u128).wrapping_mul(PRIME))
    }

    fn path(&self, key: &[u8]) -> PathBuf {
        self.directory.join(format!("{:032x}", Self::hash(&[key])))
    }

    /// What was kept for `key`.
    pub fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        let mut file = std::fs::read(self.path(key)).ok()?;
        // The magic, the length of the key, the key, the value, their hash.
        let rest = file.strip_prefix(&Self::MAGIC)?;
        let (length, rest) = rest.split_first_chunk::<8>()?;
        let (known, rest) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(*length)).ok()?)?;
        let (value, hash) = rest.split_last_chunk::<16>()?;
        if known != key || Self::hash(&[known, value]).to_le_bytes() != *hash {
            return None;
        }
        let start = Self::MAGIC.len() + 8 + key.len();
        let end = file.len() - 16;
        file.truncate(end);
        file.drain(..start);
        Some(file)
    }

    /// Keeps `value` for `key`.
    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<()> {
        // Written beside its place and moved there, so that nobody reads half.
        let path = self.path(key);
        let failed = |error| Error::File(format!("the file {}: {error}", path.display()));
        let (partial, file) = Self::partial(&path).map_err(failed)?;
        let write = |mut file: File| -> std::io::Result<()> {
            let hash = Self::hash(&[key, value]).to_le_bytes();
            let parts = [&Self::MAGIC[..], &(key.len() as u64).to_le_bytes(), key, value, &hash];
            parts.into_iter().try_for_each(|part| file.write_all(part))
        };
        // (The file is closed before it is moved.)
        write(file).and_then(|()| std::fs::rename(&partial, &path)).map_err(|error| {
            let _ = std::fs::remove_file(&partial);
            failed(error)
        })
    }

    /// A new file beside `path`. Processes in different containers can have
    /// the same number, so a name may be taken.
    fn partial(path: &Path) -> std::io::Result<(PathBuf, File)> {
        static NUMBER: AtomicUsize = AtomicUsize::new(0);
        const TRIES: usize = 1000;
        let mut tries = 0;
        loop {
            let number = NUMBER.fetch_add(1, Ordering::Relaxed);
            let partial = path.with_extension(format!("{}-{number}", std::process::id()));
            tries += 1;
            match File::create_new(&partial) {
                Err(error) if error.kind() == ErrorKind::AlreadyExists && tries < TRIES => {}
                result => return result.map(|file| (partial, file)),
            }
        }
    }
}
