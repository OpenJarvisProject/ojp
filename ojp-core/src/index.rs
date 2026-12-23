//! An index of a folder: every file under it, with size and date, saved in the assistant's own data
//! folder (`indexes/`), and a short summary for the model. Nothing in the folder is changed: it is only
//! walked. Hidden files, private folders (see `tools_ext::SECRET_PATHS`), links and other disks mounted
//! inside are left out, as with `list_dir`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{Context, Result, bail};

use crate::tools_ext::{resolve, roots, shorten};

/// Big trees stop here, with what was found so far.
const TIME_LIMIT: Duration = Duration::from_secs(90);
const MAX_ENTRIES: usize = 2_000_000;

struct File {
    rel: String,
    size: u64,
    modified: u64,
}

pub fn index_folder(path: &str) -> Result<String> {
    let top = resolve(if path.trim().is_empty() { "~" } else { path })?;
    if !top.is_dir() {
        bail!("{} isn't a folder", shorten(&top));
    }
    let root = roots()?.into_iter().find(|r| top.starts_with(r)).context("not a folder I may use")?;
    let started = Instant::now();
    #[cfg(unix)]
    let device = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(&top)?.dev()
    };
    let mut files: Vec<File> = Vec::new();
    let mut folders = 0usize;
    let mut unreadable = 0usize;
    let mut other_disks = 0usize;
    let mut cut_short = false;
    let mut stack: Vec<PathBuf> = vec![top.clone()];
    while let Some(dir) = stack.pop() {
        if started.elapsed() > TIME_LIMIT || files.len() + folders > MAX_ENTRIES {
            cut_short = true;
            break;
        }
        let Ok(read) = std::fs::read_dir(&dir) else {
            unreadable += 1;
            continue;
        };
        for entry in read.flatten() {
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') || crate::tools_ext::is_secret(&path, &root) {
                continue;
            }
            // Not followed: a link could lead outside the allowed folders, or in a circle.
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if meta.dev() != device {
                        other_disks += 1;
                        continue;
                    }
                }
                folders += 1;
                stack.push(path);
            } else if meta.is_file() {
                let rel = path.strip_prefix(&top).unwrap_or(&path).to_string_lossy().into_owned();
                let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                files.push(File { rel, size: meta.len(), modified });
            }
        }
    }
    files.sort_by(|a, b| a.rel.cmp(&b.rel));
    let saved = save(&top, &files)?;
    Ok(summary(&top, &files, folders, unreadable, other_disks, cut_short, started.elapsed(), &saved))
}

/// Where the index of `top` is kept: indexes/<path with / as _>.txt in the data folder.
fn index_path(top: &Path) -> PathBuf {
    let name: String = top.to_string_lossy().trim_matches('/').chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect();
    crate::tools::data_dir().join("indexes").join(format!("{}.txt", if name.is_empty() { "root" } else { &name }))
}

fn save(top: &Path, files: &[File]) -> Result<PathBuf> {
    let to = index_path(top);
    std::fs::create_dir_all(to.parent().context("index folder")?)?;
    let mut text = format!("# Index of {} ({} files). Columns: size, last changed, path inside it.\n", top.display(), files.len());
    for f in files {
        text.push_str(&format!("{}\t{}\t{}\n", size_text(f.size), day_text(f.modified), f.rel));
    }
    let part = to.with_extension("txt.part");
    std::fs::write(&part, text)?;
    std::fs::rename(&part, &to)?;
    Ok(to)
}

fn summary(top: &Path, files: &[File], folders: usize, unreadable: usize, other_disks: usize, cut_short: bool, took: Duration, saved: &Path) -> String {
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut out = format!(
        "Indexed {}: {} files in {} folders, {} in all ({:.0} s). Nothing in it was changed.",
        shorten(top),
        files.len(),
        folders,
        size_text(total),
        took.as_secs_f64().ceil()
    );
    if cut_short {
        out.push_str(" It was too big to finish, so this covers only part of it.");
    }
    if unreadable > 0 {
        out.push_str(&format!(" {unreadable} folders couldn't be opened (no permission)."));
    }
    if other_disks > 0 {
        out.push_str(&format!(" {other_disks} folders are other disks mounted inside and were left out."));
    }
    // What is directly inside, by size.
    let mut inside: HashMap<&str, (u64, usize, bool)> = HashMap::new();
    for f in files {
        let (first, nested) = match f.rel.split_once('/') {
            Some((first, _)) => (first, true),
            None => (f.rel.as_str(), false),
        };
        let e = inside.entry(first).or_insert((0, 0, nested));
        e.0 += f.size;
        e.1 += 1;
    }
    let mut inside: Vec<_> = inside.into_iter().collect();
    inside.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    if !inside.is_empty() {
        out.push_str("\n\nBiggest things directly inside:");
        for (name, (size, count, folder)) in inside.iter().take(12) {
            if *folder {
                out.push_str(&format!("\n- {name}/: {} files, {}", count, size_text(*size)));
            } else {
                out.push_str(&format!("\n- {name}: {}", size_text(*size)));
            }
        }
        if inside.len() > 12 {
            out.push_str(&format!("\n- and {} more", inside.len() - 12));
        }
    }
    let mut kinds: HashMap<&str, (u64, usize)> = HashMap::new();
    for f in files {
        let e = kinds.entry(kind(&f.rel)).or_insert((0, 0));
        e.0 += f.size;
        e.1 += 1;
    }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    if !kinds.is_empty() {
        out.push_str("\n\nKinds of files: ");
        out.push_str(&kinds.iter().map(|(k, (size, count))| format!("{k} {count} ({})", size_text(*size))).collect::<Vec<_>>().join(", "));
    }
    let mut biggest: Vec<&File> = files.iter().collect();
    biggest.sort_by(|a, b| b.size.cmp(&a.size));
    if !biggest.is_empty() {
        out.push_str("\n\nBiggest files:");
        for f in biggest.iter().take(5) {
            out.push_str(&format!("\n- {} ({})", f.rel, size_text(f.size)));
        }
    }
    if let Some(newest) = files.iter().max_by_key(|f| f.modified) {
        out.push_str(&format!("\n\nLast change: {}, {}", day_text(newest.modified), newest.rel));
    }
    out.push_str(&format!(
        "\n\nThe full list (every file with its size and date) is saved in {}. (For you, not to tell the user: when asked later where something in this folder is, search that list with check_command `grep -i WORD '{}'`.)",
        shorten(saved),
        saved.display()
    ));
    out
}

fn kind(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" | "wmv" | "flv" | "ts" => "videos",
        "jpg" | "jpeg" | "png" | "gif" | "webp" | "heic" | "bmp" | "svg" | "tif" | "tiff" | "avif" | "raw" | "dng" => "pictures",
        "mp3" | "flac" | "ogg" | "opus" | "wav" | "m4a" | "aac" | "wma" => "music and sound",
        "pdf" | "doc" | "docx" | "odt" | "txt" | "md" | "rtf" | "epub" | "xls" | "xlsx" | "ods" | "csv" | "ppt" | "pptx" | "odp" => "documents",
        "zip" | "tar" | "gz" | "xz" | "zst" | "7z" | "rar" | "bz2" | "tgz" => "archives",
        "iso" | "img" | "qcow2" | "vdi" | "vmdk" => "disk images",
        "gguf" | "safetensors" | "bin" | "pt" | "onnx" => "model and binary files",
        "apk" | "deb" | "rpm" | "appimage" | "exe" | "msi" | "flatpak" => "installers and apps",
        "rs" | "py" | "js" | "ts" | "c" | "h" | "cpp" | "go" | "java" | "kt" | "sh" | "toml" | "json" | "yaml" | "yml" | "html" | "css" | "slint" | "gd" | "lua" => "code and settings",
        _ => "other",
    }
}

fn size_text(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} KB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

fn day_text(epoch: u64) -> String {
    let (y, m, d) = crate::when::date(crate::when::local(epoch).day);
    format!("{y}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_is_indexed_without_being_changed() {
        let (_guard, home) = crate::tools_ext::tests::fake_home();
        // The index goes into the fake home's data folder, not the real one.
        let data = std::env::var_os("XDG_DATA_HOME");
        unsafe { std::env::set_var("XDG_DATA_HOME", home.join(".local/share")) };
        let top = home.join("Stuff");
        std::fs::create_dir_all(top.join("Films/old")).unwrap();
        std::fs::create_dir_all(top.join(".hidden")).unwrap();
        std::fs::create_dir_all(top.join(".ssh")).unwrap();
        std::fs::write(top.join("Films/a.mp4"), vec![0u8; 3000]).unwrap();
        std::fs::write(top.join("Films/old/b.mkv"), vec![0u8; 2000]).unwrap();
        std::fs::write(top.join("list.txt"), "milk").unwrap();
        std::fs::write(top.join(".hidden/secret.txt"), "x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc", top.join("etc-link")).unwrap();
        let before = listing(&top);
        let text = index_folder("~/Stuff").unwrap();
        assert_eq!(listing(&top), before, "the folder changed");
        assert!(text.contains("3 files in 2 folders"), "{text}");
        assert!(text.contains("- Films/: 2 files, 5 KB"), "{text}");
        assert!(text.contains("videos 2 (5 KB)"), "{text}");
        assert!(!text.contains("secret") && !text.contains("etc"), "{text}");
        let saved = std::fs::read_to_string(index_path(&top.canonicalize().unwrap())).unwrap();
        assert!(saved.lines().any(|l| l.ends_with("\tFilms/old/b.mkv") && l.starts_with("2 KB\t")), "{saved}");
        assert_eq!(saved.lines().count(), 4, "{saved}");
        assert!(index_folder("/etc").is_err());
        match data {
            Some(d) => unsafe { std::env::set_var("XDG_DATA_HOME", d) },
            None => unsafe { std::env::remove_var("XDG_DATA_HOME") },
        }
    }

    fn listing(dir: &Path) -> Vec<(PathBuf, u64)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let m = std::fs::symlink_metadata(e.path()).unwrap();
                if m.is_dir() {
                    stack.push(e.path());
                }
                out.push((e.path(), m.len()));
            }
        }
        out.sort();
        out
    }
}
