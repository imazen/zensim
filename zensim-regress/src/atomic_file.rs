use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::RegressError;

/// Publish only completed files. The sibling stays on the same filesystem
/// as the destination, even when the system temp directory is elsewhere.
pub(crate) fn write_atomic(
    dest: &Path,
    write: impl FnOnce(&Path) -> Result<(), RegressError>,
) -> Result<(), RegressError> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let parent = dest
        .parent()
        .ok_or_else(|| RegressError::io(dest, std::io::Error::from(ErrorKind::InvalidInput)))?;
    fs::create_dir_all(parent).map_err(|e| RegressError::io(parent, e))?;
    #[cfg(windows)]
    let replacing = dest.exists();

    // Reserve the name exclusively. A crashed process may have left a
    // sibling behind, and containers can share a cache and a PID.
    let pid = std::process::id();
    let tmp = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".zensim-{pid}-{id}.tmp"));
        if path == dest {
            continue;
        }
        match fs::File::create_new(&path) {
            Ok(_) => break path,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(RegressError::io(path, e)),
        }
    };

    let mut cleanup = Cleanup(Some(&tmp));
    write(&tmp)?;
    match fs::rename(&tmp, dest) {
        Ok(()) => {
            cleanup.0 = None;
            Ok(())
        }
        // Windows can refuse to replace a concurrent winner. Never mask
        // failure to overwrite an existing file (including a reserved temp).
        #[cfg(windows)]
        Err(e)
            if !replacing
                && matches!(
                    e.kind(),
                    ErrorKind::AlreadyExists | ErrorKind::PermissionDenied
                )
                && dest.is_file() =>
        {
            Ok(())
        }
        Err(e) => Err(RegressError::io(dest, e)),
    }
}

struct Cleanup<'a>(Option<&'a Path>);

impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.0 {
            let _ = fs::remove_file(path);
        }
    }
}
