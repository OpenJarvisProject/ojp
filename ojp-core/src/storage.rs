//! Where model files live. On Android the user picks phone storage or an
//! SD card (each app gets a private folder on both, no permission needed);
//! on desktop there is a single location. The choice is saved as
//! `[models] location` in config.toml, preserving the file's comments.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct Location {
    /// Shown to the user, e.g. "Phone storage" or "SD card".
    pub label: String,
    /// Base directory; models go in `<path>/models/`.
    pub path: PathBuf,
}

impl Location {
    /// Free bytes on the filesystem holding this location.
    pub fn free_bytes(&self) -> Option<u64> {
        free_bytes(&self.path)
    }
}

#[cfg(unix)]
fn free_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: c_path is a valid NUL-terminated string and stat is a
    // properly sized out-parameter.
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    Some(stat.f_bavail as u64 * stat.f_frsize as u64)
}

#[cfg(not(unix))]
fn free_bytes(_path: &Path) -> Option<u64> {
    None
}

/// Persist the chosen location in config.toml, keeping comments and
/// everything else in the file unchanged.
pub fn save_location(config_path: &Path, location: &Path) -> Result<()> {
    set_config_value(config_path, "models", "location", toml_edit::value(location.to_string_lossy().as_ref()))
}

/// Remember that the user chose router-only (`[download] skip_main`).
pub fn save_skip_main(config_path: &Path) -> Result<()> {
    set_bool(config_path, "download", "skip_main", true)
}

/// Set `[table] key = <bool>` in config.toml, preserving the rest.
pub fn set_bool(config_path: &Path, table: &str, key: &str, value: bool) -> Result<()> {
    set_config_value(config_path, table, key, toml_edit::value(value))
}

/// Set `[table] key = "<string>"` in config.toml, preserving the rest.
pub fn set_f64(config_path: &Path, table: &str, key: &str, value: f64) -> Result<()> {
    set_config_value(config_path, table, key, toml_edit::value(value))
}

pub fn set_str(config_path: &Path, table: &str, key: &str, value: &str) -> Result<()> {
    set_config_value(config_path, table, key, toml_edit::value(value))
}

/// Read a JSON store file. A missing file is an empty store. A file that can't be read or understood
/// (cut short by a crash, a bad disk, edited by hand) is copied aside first, as `<name>.damaged-<id>`,
/// so the next save, which starts from empty, doesn't destroy what may still be recovered from it.
pub fn load_json<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            keep_damaged(path, &bytes, &e.to_string());
            T::default()
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => T::default(),
        Err(e) => {
            eprintln!("ojp: couldn't read {}: {e}", path.display());
            T::default()
        }
    }
}

/// Keep a copy of a store file that couldn't be read, once per distinct content; returns its path.
pub fn keep_damaged(path: &Path, bytes: &[u8], why: &str) -> Option<PathBuf> {
    // FNV-1a: the same damaged content is kept once, however often it is read.
    let id = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    let mut name = path.file_name()?.to_os_string();
    name.push(format!(".damaged-{id:016x}"));
    let copy = path.with_file_name(name);
    if !copy.exists() {
        if let Err(e) = write_atomic(&copy, bytes) {
            eprintln!("ojp: {} is damaged ({why}) and couldn't be copied aside: {e}", path.display());
            return None;
        }
        eprintln!("ojp: {} is damaged ({why}); kept a copy as {}", path.display(), copy.display());
    }
    Some(copy)
}

/// Replace a file all at once: a crash leaves the old one or the new one, never half of either. The new
/// file is readable by the user only.
pub fn write_atomic(path: &Path, body: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent()
        && !dir.exists()
    {
        // Folders made for the user's files are theirs alone too (not even the names can be listed).
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(dir)?;
    }
    let mut tmp_name = path.file_name().context("no file name")?.to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        if tmp.exists() {
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
    }
    let mut file = options.open(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
    std::io::Write::write_all(&mut file, body)?;
    // On the disk before the rename, so a power cut can't leave an empty file under the real name.
    file.sync_all()?;
    std::fs::rename(&tmp, path).with_context(|| format!("saving {}", path.display()))
}

/// Set `[table] key = value` in config.toml, preserving the rest of the file.
fn set_config_value(config_path: &Path, table: &str, key: &str, value: toml_edit::Item) -> Result<()> {
    // Only a missing file starts empty: one that can't be read must not be replaced by a single setting.
    let text = match std::fs::read_to_string(config_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", config_path.display())),
    };
    let mut doc: toml_edit::DocumentMut = text.parse().with_context(|| format!("parsing {}", config_path.display()))?;
    if !doc.contains_table(table) {
        doc[table] = toml_edit::table();
    }
    doc[table][key] = value;
    write_atomic(config_path, doc.to_string().as_bytes())
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_damaged_store_is_kept_aside_once() {
        let dir = std::env::temp_dir().join(format!("ojp-damaged-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("peers.json");
        assert_eq!(load_json::<Vec<u32>>(&path), Vec::<u32>::new(), "missing is empty");
        std::fs::write(&path, b"[1, 2, 3").unwrap();
        assert!(load_json::<Vec<u32>>(&path).is_empty());
        assert!(load_json::<Vec<u32>>(&path).is_empty());
        write_atomic(&path, b"[4]").unwrap();
        assert_eq!(load_json::<Vec<u32>>(&path), [4]);
        let copies: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n != "peers.json").collect();
        assert_eq!(copies.len(), 1, "{copies:?}");
        assert!(copies[0].starts_with("peers.json.damaged-"));
        assert_eq!(std::fs::read(dir.join(&copies[0])).unwrap(), b"[1, 2, 3");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_unreadable_config_is_not_replaced_by_one_setting() {
        let dir = std::env::temp_dir().join(format!("ojp-unreadable-config-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, b"[brain]\nname = \"caf\xe9\"\n").unwrap();
        assert!(set_bool(&path, "daemon", "remote", true).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"[brain]\nname = \"caf\xe9\"\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    use super::*;

    #[test]
    fn save_location_keeps_comments_and_other_keys() {
        let dir = std::env::temp_dir().join("ojp-storage-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, "# keep me\n[models]\n# and me\ngpu_layers = 5\n").unwrap();
        save_location(&path, Path::new("/sd/ojp")).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# keep me") && text.contains("# and me") && text.contains("gpu_layers = 5"));
        let config: crate::Config = toml::from_str(&text).unwrap();
        assert_eq!(config.models.location.as_deref(), Some(Path::new("/sd/ojp")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn free_bytes_of_temp_dir_is_known() {
        assert!(free_bytes(&std::env::temp_dir()).is_some());
    }
}
