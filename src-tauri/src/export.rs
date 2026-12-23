//! Result export: writes the files the GUI prepares (CSV text, PNG images) into
//! a new folder inside a folder the user picked.
//!
//! The GUI can only ever write into a folder this module created during the
//! session, never overwrite a file, and never leave that folder. An export that
//! fails half way can be discarded: only what this module created goes.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use base64::Engine as _;
use serde::Deserialize;

/// One file to write: `path` is relative to the export folder (`a.csv` or `images/b.png`).
#[derive(Debug, Deserialize)]
pub struct ExportFile {
    pub path: String,
    /// UTF-8 text content.
    #[serde(default)]
    pub text: Option<String>,
    /// Binary content, base64 encoded.
    #[serde(default)]
    pub base64: Option<String>,
}

/// Folders created by [`Exports::create`] in this session (only they can be
/// written to), each with the files and sub-folders written into it, oldest first.
#[derive(Default)]
pub struct Exports {
    folders: Mutex<HashMap<PathBuf, Vec<PathBuf>>>,
}

/// Deepest relative path the GUI may write: a file, or a file in one sub-folder.
const MAX_DEPTH: usize = 2;
/// How many `-2`, `-3`, ... suffixes are tried when the folder name is taken.
const MAX_SUFFIX: u32 = 99;

/// A plain file or folder name: no separators, no `.` / `..`, nothing hidden.
fn check_name(name: &str) -> Result<(), String> {
    let bad = name.is_empty()
        || name.starts_with('.')
        || name.contains(['/', '\\', '\0'])
        || name.chars().any(char::is_control);
    if bad {
        Err(format!("invalid name: {name:?}"))
    } else {
        Ok(())
    }
}

fn relative(path: &str) -> Result<PathBuf, String> {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.len() > MAX_DEPTH {
        return Err(format!("path too deep: {path:?}"));
    }
    for part in &parts {
        check_name(part)?;
    }
    Ok(parts.iter().collect())
}

/// The bytes of `file`, from its text or its base64.
fn content(file: &ExportFile) -> Result<Vec<u8>, String> {
    match (&file.text, &file.base64) {
        (Some(t), None) => Ok(t.as_bytes().to_vec()),
        (None, Some(b)) => base64::engine::general_purpose::STANDARD
            .decode(b)
            .map_err(|e| format!("{}: bad base64: {e}", file.path)),
        _ => Err(format!("{}: give exactly one of text / base64", file.path)),
    }
}

fn not_ours(folder: &Path) -> String {
    format!("not an export folder: {}", folder.display())
}

impl Exports {
    /// Refuse a folder [`Exports::create`] did not make.
    fn check_ours(&self, folder: &Path) -> Result<(), String> {
        if self.folders.lock().unwrap().contains_key(folder) {
            Ok(())
        } else {
            Err(not_ours(folder))
        }
    }

    /// Remember that `path` was created in `folder`, so `discard` can remove it.
    fn record(&self, folder: &Path, path: &Path) {
        if let Some(list) = self.folders.lock().unwrap().get_mut(folder) {
            list.push(path.to_path_buf());
        }
    }

    /// Create `<dir>/<name>` (or `<name>-2`, ... when taken) and allow writing into it.
    pub fn create(&self, dir: &Path, name: &str) -> Result<PathBuf, String> {
        if !dir.is_absolute() || !dir.is_dir() {
            return Err(format!("not a folder: {}", dir.display()));
        }
        check_name(name)?;
        for n in 1..=MAX_SUFFIX {
            let candidate = if n == 1 {
                dir.join(name)
            } else {
                dir.join(format!("{name}-{n}"))
            };
            match fs::create_dir(&candidate) {
                Ok(()) => {
                    self.folders
                        .lock()
                        .unwrap()
                        .insert(candidate.clone(), Vec::new());
                    return Ok(candidate);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("cannot create {}: {e}", candidate.display())),
            }
        }
        Err(format!(
            "no free folder name for {name:?} in {}",
            dir.display()
        ))
    }

    /// Write new files into a folder made by [`Exports::create`]; returns how many were written.
    pub fn write(&self, folder: &Path, files: &[ExportFile]) -> Result<usize, String> {
        self.check_ours(folder)?;
        // Check everything first, so a bad entry writes nothing.
        let mut planned = Vec::with_capacity(files.len());
        for f in files {
            let rel = relative(&f.path)?;
            debug_assert!(rel.components().all(|c| matches!(c, Component::Normal(_))));
            planned.push((folder.join(rel), content(f)?));
        }
        for (target, bytes) in &planned {
            // At most one sub-folder deep (MAX_DEPTH), so the parent is the folder or one in it.
            let parent = target.parent().unwrap_or(folder);
            if parent != folder {
                match fs::create_dir(parent) {
                    Ok(()) => self.record(folder, parent),
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(format!("cannot create {}: {e}", parent.display())),
                }
            }
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)
                .map_err(|e| format!("cannot write {}: {e}", target.display()))?;
            self.record(folder, target);
            out.write_all(bytes)
                .map_err(|e| format!("cannot write {}: {e}", target.display()))?;
        }
        Ok(planned.len())
    }

    /// Remove an unfinished export: the files and sub-folders [`Exports::write`]
    /// created, then the folder itself. Anything else found there (put by someone
    /// else) is left, with the folders holding it. Returns whether the folder is gone;
    /// either way it can no longer be written to.
    pub fn discard(&self, folder: &Path) -> Result<bool, String> {
        let written = self
            .folders
            .lock()
            .unwrap()
            .remove(folder)
            .ok_or_else(|| not_ours(folder))?;
        for path in written.iter().rev() {
            // A sub-folder is listed before its files, so it is empty by the time it comes up.
            let _ = if path.is_dir() {
                fs::remove_dir(path)
            } else {
                fs::remove_file(path)
            };
        }
        Ok(fs::remove_dir(folder).is_ok())
    }

    /// `open -R <folder>`: shows a folder made by [`Exports::create`] selected in Finder.
    pub fn reveal_command(&self, folder: &Path) -> Result<Command, String> {
        self.check_ours(folder)?;
        let mut cmd = Command::new("/usr/bin/open");
        cmd.arg("-R").arg(folder);
        Ok(cmd)
    }

    pub fn reveal(&self, folder: &Path) -> Result<(), String> {
        let status = self
            .reveal_command(folder)?
            .status()
            .map_err(|e| format!("cannot open Finder: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("cannot open Finder: {status}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A fresh, empty folder under the system temp dir.
    fn scratch() -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "kizuki-export-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn text(path: &str, t: &str) -> ExportFile {
        ExportFile {
            path: path.into(),
            text: Some(t.into()),
            base64: None,
        }
    }

    #[test]
    fn creates_a_new_folder_and_writes_text_and_binary_files() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "基板配線_m_20261220-120000").unwrap();
        assert_eq!(folder, dir.join("基板配線_m_20261220-120000"));
        let png = ExportFile {
            path: "images/001_a.png".into(),
            text: None,
            base64: Some("AAEC/w==".into()),
        };
        assert_eq!(
            ex.write(&folder, &[text("images.csv", "\u{feff}a,b\r\n"), png])
                .unwrap(),
            2
        );
        assert_eq!(
            fs::read_to_string(folder.join("images.csv")).unwrap(),
            "\u{feff}a,b\r\n"
        );
        assert_eq!(
            fs::read(folder.join("images/001_a.png")).unwrap(),
            vec![0, 1, 2, 255]
        );
        // Later batches go into the same folder.
        assert_eq!(
            ex.write(&folder, &[text("images/002_b.png", "x")]).unwrap(),
            1
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn adds_a_suffix_when_the_folder_name_is_taken() {
        let dir = scratch();
        let ex = Exports::default();
        let a = ex.create(&dir, "run").unwrap();
        let b = ex.create(&dir, "run").unwrap();
        assert_eq!(a, dir.join("run"));
        assert_eq!(b, dir.join("run-2"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_bad_destinations_and_names() {
        let dir = scratch();
        let ex = Exports::default();
        assert!(ex.create(Path::new("relative/dir"), "x").is_err());
        assert!(ex.create(&dir.join("missing"), "x").is_err());
        for name in ["", ".", "..", ".hidden", "a/b", "a\\b", "a\nb"] {
            assert!(ex.create(&dir, name).is_err(), "{name:?}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn writes_only_into_folders_it_created() {
        let dir = scratch();
        let ex = Exports::default();
        assert!(ex.write(&dir, &[text("a.csv", "x")]).is_err());
        assert!(!dir.join("a.csv").exists());
        // Another instance's folder is not ours either.
        let folder = Exports::default().create(&dir, "other").unwrap();
        assert!(ex.write(&folder, &[text("a.csv", "x")]).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_paths_that_leave_the_folder_and_writes_nothing() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "run").unwrap();
        for bad in [
            "../x.csv",
            "/etc/x",
            "a/../../x",
            "./x",
            "a/b/c.png",
            "",
            "images/",
            ".x",
        ] {
            let files = [text("ok.csv", "x"), text(bad, "x")];
            assert!(ex.write(&folder, &files).is_err(), "{bad:?}");
            assert!(
                !folder.join("ok.csv").exists(),
                "{bad:?} must write nothing"
            );
        }
        assert!(!dir.join("x.csv").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn never_overwrites_a_file() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "run").unwrap();
        ex.write(&folder, &[text("a.csv", "first")]).unwrap();
        assert!(ex.write(&folder, &[text("a.csv", "second")]).is_err());
        assert_eq!(fs::read_to_string(folder.join("a.csv")).unwrap(), "first");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn discards_an_unfinished_export_and_only_what_it_wrote() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "run").unwrap();
        ex.write(&folder, &[text("a.csv", "x"), text("images/1.png", "x")])
            .unwrap();
        // The next batch fails half way: the first file is written, the second exists.
        fs::write(folder.join("images/3.png"), "someone else's").unwrap();
        assert!(ex
            .write(
                &folder,
                &[text("images/2.png", "x"), text("images/3.png", "x")]
            )
            .is_err());
        assert!(folder.join("images/2.png").exists());

        // Someone else's file stays, with the folders holding it.
        assert_eq!(ex.discard(&folder), Ok(false));
        assert!(!folder.join("a.csv").exists());
        assert!(!folder.join("images/1.png").exists());
        assert!(!folder.join("images/2.png").exists());
        assert_eq!(
            fs::read_to_string(folder.join("images/3.png")).unwrap(),
            "someone else's"
        );
        // Discarded folders take no more files and cannot be discarded again.
        assert!(ex.write(&folder, &[text("b.csv", "x")]).is_err());
        assert!(ex.discard(&folder).is_err());

        let clean = ex.create(&dir, "clean").unwrap();
        ex.write(&clean, &[text("a.csv", "x"), text("images/1.png", "x")])
            .unwrap();
        assert_eq!(ex.discard(&clean), Ok(true));
        assert!(!clean.exists());
        // Never someone else's folder.
        assert!(ex.discard(&dir).is_err());
        assert!(dir.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn needs_exactly_one_kind_of_content() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "run").unwrap();
        let none = ExportFile {
            path: "a".into(),
            text: None,
            base64: None,
        };
        let both = ExportFile {
            path: "b".into(),
            text: Some("x".into()),
            base64: Some("eA==".into()),
        };
        let bad = ExportFile {
            path: "c".into(),
            text: None,
            base64: Some("not base64!".into()),
        };
        for f in [none, both, bad] {
            assert!(ex.write(&folder, &[f]).is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reveals_only_its_own_folders_in_finder() {
        let dir = scratch();
        let ex = Exports::default();
        let folder = ex.create(&dir, "run").unwrap();
        let cmd = ex.reveal_command(&folder).unwrap();
        assert_eq!(cmd.get_program(), "/usr/bin/open");
        let args: Vec<_> = cmd.get_args().collect();
        assert_eq!(args, [std::ffi::OsStr::new("-R"), folder.as_os_str()]);
        assert!(ex.reveal_command(&dir).is_err());
        assert!(ex.reveal_command(Path::new("/Applications")).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_files_from_the_gui_json() {
        let files: Vec<ExportFile> = serde_json::from_str(
            r#"[{"path": "a.csv", "text": "x"}, {"path": "b.png", "base64": "eA=="}]"#,
        )
        .unwrap();
        assert_eq!(files[0].text.as_deref(), Some("x"));
        assert_eq!(files[1].base64.as_deref(), Some("eA=="));
    }
}
