//! Directories for the files of a test.

use std::path::PathBuf;

/// A place for a directory in that of the system for temporary files, where nothing is at first
/// and nothing after the test.
pub struct Directory(pub PathBuf);

impl Directory {
    /// Tests that run at the same time need different names.
    pub fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mibri-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Self(path)
    }

    pub fn files(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.0).unwrap().map(|entry| entry.unwrap().path()).collect()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
