//! Is the Python environment ready? Checked before the engine is started, so
//! the GUI can ask the user to run `scripts/setup_python.sh` instead of failing.

use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Why the engine cannot start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Problem {
    /// The interpreter (normally `<root>/.venv/bin/python`) does not exist.
    NoPython,
    PythonTooOld,
    MissingPackages,
    /// The check itself crashed or printed something unexpected.
    CheckFailed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EnvStatus {
    pub ready: bool,
    pub problem: Option<Problem>,
    /// Interpreter that was checked.
    pub python: String,
    pub python_version: Option<String>,
    pub min_python: Option<String>,
    /// pip package names that are not installed.
    pub missing: Vec<String>,
    /// Error output when the check failed.
    pub detail: String,
    /// What the user should run in Terminal to fix it; empty for the engine
    /// shipped inside the app, which only reinstalling the app can repair.
    pub setup_command: String,
    /// The checked environment is the one shipped inside the app.
    pub bundled: bool,
}

/// What `python -m methods.check_env` prints.
#[derive(Deserialize)]
struct CheckOutput {
    ok: bool,
    python: Option<String>,
    min_python: Option<String>,
    #[serde(default)]
    python_too_old: bool,
    #[serde(default)]
    missing: Vec<String>,
}

const DETAIL_LIMIT: usize = 2000;

/// `bash '<root>/scripts/setup_python.sh'`, quoted for a POSIX shell.
pub fn setup_command(root: &Path) -> String {
    let script = root.join("scripts").join("setup_python.sh");
    let quoted = script.to_string_lossy().replace('\'', r"'\''");
    format!("bash '{quoted}'")
}

/// Run `python -m methods.check_env` in the project root, the way the engine runs.
pub fn check_environment(config: &crate::engine::EngineConfig) -> EnvStatus {
    let mut status = check_with(
        &config.program,
        &["-m", "methods.check_env"],
        &config.workdir,
        &config.env,
    );
    if config.bundled {
        status.bundled = true;
        status.setup_command = String::new();
    }
    status
}

pub fn check_with(
    program: &Path,
    args: &[&str],
    root: &Path,
    env: &[(String, String)],
) -> EnvStatus {
    let root_display = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut status = EnvStatus {
        ready: false,
        problem: None,
        python: program.to_string_lossy().into_owned(),
        python_version: None,
        min_python: None,
        missing: vec![],
        detail: String::new(),
        setup_command: setup_command(&root_display),
        bundled: false,
    };
    if !root.is_dir() {
        status.problem = Some(Problem::CheckFailed);
        status.detail = format!("project folder not found: {}", root.display());
        return status;
    }
    let output = match Command::new(program)
        .args(args)
        .current_dir(root)
        .envs(env.iter().map(|(k, v)| (k, v)))
        .output()
    {
        Ok(output) => output,
        Err(e) => {
            // Not found (the usual case: no .venv yet), or not executable / wrong current dir.
            status.problem = Some(Problem::NoPython);
            status.detail = e.to_string();
            return status;
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed = stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<CheckOutput>(line).ok());
    let Some(check) = parsed else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let text = format!("{}{}", stderr.trim(), stdout.trim());
        let start = text.len().saturating_sub(DETAIL_LIMIT);
        let start = (start..=text.len())
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(text.len());
        status.problem = Some(Problem::CheckFailed);
        status.detail = text[start..].to_string();
        return status;
    };
    status.python_version = check.python;
    status.min_python = check.min_python;
    status.missing = check.missing;
    status.ready = check.ok;
    status.problem = if check.ok {
        None
    } else if check.python_too_old {
        Some(Problem::PythonTooOld)
    } else if !status.missing.is_empty() {
        Some(Problem::MissingPackages)
    } else {
        Some(Problem::CheckFailed)
    };
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(script: &str) -> EnvStatus {
        check_with(
            Path::new("/bin/sh"),
            &["-c", script],
            &std::env::temp_dir(),
            &[],
        )
    }

    #[test]
    fn ready_when_the_check_passes() {
        let s = sh(
            r#"echo '{"ok": true, "python": "3.13.2", "min_python": "3.10", "python_too_old": false, "missing": []}'"#,
        );
        assert!(s.ready, "{s:?}");
        assert_eq!(s.problem, None);
        assert_eq!(s.python_version.as_deref(), Some("3.13.2"));
    }

    #[test]
    fn missing_interpreter_is_no_python() {
        let s = check_with(
            Path::new("/no/such/.venv/bin/python"),
            &["-m", "x"],
            &std::env::temp_dir(),
            &[],
        );
        assert!(!s.ready);
        assert_eq!(s.problem, Some(Problem::NoPython));
        assert_eq!(s.python, "/no/such/.venv/bin/python");
    }

    #[test]
    fn missing_packages_are_listed() {
        let s = sh(
            r#"echo '{"ok": false, "python": "3.12.1", "min_python": "3.10", "python_too_old": false, "missing": ["numpy", "pillow"]}'; exit 1"#,
        );
        assert_eq!(s.problem, Some(Problem::MissingPackages));
        assert_eq!(s.missing, vec!["numpy", "pillow"]);
    }

    #[test]
    fn old_python_is_reported_before_missing_packages() {
        let s = sh(
            r#"echo '{"ok": false, "python": "3.9.6", "min_python": "3.10", "python_too_old": true, "missing": ["numpy"]}'; exit 1"#,
        );
        assert_eq!(s.problem, Some(Problem::PythonTooOld));
        assert_eq!(s.python_version.as_deref(), Some("3.9.6"));
        assert_eq!(s.min_python.as_deref(), Some("3.10"));
    }

    #[test]
    fn unreadable_output_is_check_failed_with_the_error_text() {
        let s = sh("echo 'Traceback: boom' >&2; exit 2");
        assert_eq!(s.problem, Some(Problem::CheckFailed));
        assert!(s.detail.contains("Traceback: boom"), "{}", s.detail);
    }

    #[test]
    fn setup_command_quotes_the_script_path() {
        assert_eq!(
            setup_command(Path::new("/Users/a b/kizuki")),
            "bash '/Users/a b/kizuki/scripts/setup_python.sh'"
        );
        assert_eq!(
            setup_command(Path::new("/x/it's")),
            r#"bash '/x/it'\''s/scripts/setup_python.sh'"#
        );
        assert!(sh("exit 1")
            .setup_command
            .ends_with("/scripts/setup_python.sh'"));
    }

    #[test]
    fn missing_project_folder_is_check_failed() {
        let s = check_with(
            Path::new("/bin/sh"),
            &["-c", "exit 0"],
            Path::new("/no/such/project"),
            &[],
        );
        assert_eq!(s.problem, Some(Problem::CheckFailed));
        assert!(s.detail.contains("/no/such/project"));
    }

    #[test]
    fn serializes_problem_in_snake_case_for_the_gui() {
        let s = sh("exit 3");
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["problem"], "check_failed");
        assert_eq!(v["ready"], false);
    }

    #[test]
    fn real_repository_environment_is_ready() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let python = root.join(".venv/bin/python");
        if !python.exists() {
            // CI sets KIZUKI_REQUIRE_VENV so this test cannot pass by being skipped.
            assert!(
                std::env::var_os("KIZUKI_REQUIRE_VENV").is_none(),
                "no .venv in the repository"
            );
            eprintln!("skipped: no .venv in the repository");
            return;
        }
        let config = crate::engine::EngineConfig::resolve(None, None, None);
        assert_eq!(config.program, python);
        assert!(check_environment(&config).ready);
    }

    #[test]
    fn the_check_runs_with_the_engine_environment() {
        let s = check_with(
            Path::new("/bin/sh"),
            &[
                "-c",
                r#"echo "{\"ok\": true, \"python\": \"$KIZUKI_TEST_VALUE\"}""#,
            ],
            &std::env::temp_dir(),
            &[("KIZUKI_TEST_VALUE".into(), "3.99.0".into())],
        );
        assert_eq!(s.python_version.as_deref(), Some("3.99.0"));
    }

    #[test]
    fn a_broken_bundled_engine_offers_no_setup_script() {
        let mut config =
            crate::engine::EngineConfig::resolve(Some("/no/such/app".into()), None, None);
        config.bundled = true;
        let s = check_environment(&config);
        assert!(s.bundled && !s.ready);
        assert_eq!(s.setup_command, "");
    }
}
