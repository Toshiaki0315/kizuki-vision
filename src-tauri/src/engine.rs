//! Bridge to the Python analysis engine (`python -m methods.gui_server`).
//!
//! The engine is started lazily on the first request and kept alive, so fitted
//! detectors stay cached between requests. Protocol: one JSON object per line
//! on stdin, one JSON answer per line on stdout. If the process dies, the next
//! request starts a fresh one.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use serde_json::{json, Value};

/// How to start the engine process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub workdir: PathBuf,
}

impl EngineConfig {
    /// Resolve the project root and Python interpreter.
    ///
    /// `KIZUKI_ROOT` overrides the project root (default: the repository this
    /// binary was built from). `KIZUKI_PYTHON` overrides the interpreter
    /// (default: `<root>/.venv/bin/python`, falling back to `python3`).
    pub fn resolve(root_env: Option<String>, python_env: Option<String>) -> Self {
        let workdir = root_env
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".."));
        let program = python_env.map(PathBuf::from).unwrap_or_else(|| {
            let venv = workdir.join(".venv/bin/python");
            if venv.exists() {
                venv
            } else {
                PathBuf::from("python3")
            }
        });
        Self {
            program,
            args: vec!["-m".into(), "methods.gui_server".into()],
            workdir,
        }
    }

    pub fn from_env() -> Self {
        Self::resolve(std::env::var("KIZUKI_ROOT").ok(), std::env::var("KIZUKI_PYTHON").ok())
    }
}

struct Running {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Engine {
    config: EngineConfig,
    state: Mutex<(u64, Option<Running>)>,
}

impl Engine {
    pub fn new(config: EngineConfig) -> Self {
        Self { config, state: Mutex::new((0, None)) }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn spawn(&self) -> Result<Running, String> {
        let mut child = Command::new(&self.config.program)
            .args(&self.config.args)
            .current_dir(&self.config.workdir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to start engine {:?}: {e}", self.config.program))?;
        let stdin = child.stdin.take().ok_or("engine stdin unavailable")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("engine stdout unavailable")?);
        Ok(Running { child, stdin, stdout })
    }

    /// Send one request (a JSON object) and return the engine's `result`.
    /// An engine answer with `ok: false` becomes `Err(error message)`.
    pub fn request(&self, mut payload: Value) -> Result<Value, String> {
        let obj = payload.as_object_mut().ok_or("engine request must be a JSON object")?;
        let mut guard = self.state.lock().map_err(|_| "engine lock poisoned")?;
        guard.0 += 1;
        let id = guard.0;
        obj.insert("id".into(), json!(id));
        if guard.1.is_none() {
            guard.1 = Some(self.spawn()?);
        }
        let answer = Self::exchange(guard.1.as_mut().expect("engine running"), &payload);
        if answer.is_err() {
            guard.1 = None; // drop (kills) the broken process; the next call restarts it
        }
        let answer = answer?;
        if answer.get("id") != Some(&json!(id)) {
            guard.1 = None;
            return Err(format!("engine answered out of order: {answer}"));
        }
        if answer.get("ok") == Some(&Value::Bool(true)) {
            Ok(answer.get("result").cloned().unwrap_or(Value::Null))
        } else {
            Err(answer
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("engine error")
                .to_string())
        }
    }

    fn exchange(running: &mut Running, payload: &Value) -> Result<Value, String> {
        writeln!(running.stdin, "{payload}").map_err(|e| format!("engine write failed: {e}"))?;
        running.stdin.flush().map_err(|e| format!("engine write failed: {e}"))?;
        let mut line = String::new();
        let n = running
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("engine read failed: {e}"))?;
        if n == 0 {
            return Err("engine exited unexpectedly".into());
        }
        serde_json::from_str(&line).map_err(|e| format!("engine sent invalid JSON: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in engine written in shell: answers each line with ok + echo of
    /// the request as result, keeping the id.
    fn fake(script: &str) -> Engine {
        Engine::new(EngineConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), script.into()],
            workdir: std::env::temp_dir(),
        })
    }

    const ECHO: &str = r#"while IFS= read -r l; do id=$(printf '%s' "$l" | sed 's/.*"id":\([0-9]*\).*/\1/'); printf '{"id":%s,"ok":true,"result":%s}\n' "$id" "$l"; done"#;

    #[test]
    fn resolve_uses_overrides() {
        let c = EngineConfig::resolve(Some("/proj".into()), Some("/usr/bin/py".into()));
        assert_eq!(c.workdir, PathBuf::from("/proj"));
        assert_eq!(c.program, PathBuf::from("/usr/bin/py"));
        assert_eq!(c.args, vec!["-m", "methods.gui_server"]);
    }

    #[test]
    fn resolve_falls_back_to_python3_without_venv() {
        let c = EngineConfig::resolve(Some("/nonexistent-root".into()), None);
        assert_eq!(c.program, PathBuf::from("python3"));
    }

    #[test]
    fn resolve_defaults_to_repository_venv() {
        let c = EngineConfig::resolve(None, None);
        assert!(c.workdir.join("methods").is_dir(), "{:?}", c.workdir);
        assert!(c.program.ends_with(".venv/bin/python") || c.program == PathBuf::from("python3"));
    }

    #[test]
    fn request_round_trips_and_numbers_ids() {
        let e = fake(ECHO);
        let first = e.request(json!({"cmd": "ping"})).unwrap();
        assert_eq!(first, json!({"cmd": "ping", "id": 1}));
        let second = e.request(json!({"cmd": "ping"})).unwrap();
        assert_eq!(second["id"], json!(2));
    }

    #[test]
    fn engine_error_becomes_err() {
        let e = fake(r#"while read -r l; do echo '{"id":1,"ok":false,"error":"boom"}'; done"#);
        assert_eq!(e.request(json!({"cmd": "x"})).unwrap_err(), "boom");
    }

    #[test]
    fn non_object_request_is_rejected() {
        assert!(fake(ECHO).request(json!([1, 2])).is_err());
    }

    #[test]
    fn dead_engine_is_restarted_on_next_request() {
        // Answers one request, then exits.
        let e = fake(r#"read -r l; echo '{"id":1,"ok":true,"result":"first"}'"#);
        assert_eq!(e.request(json!({})).unwrap(), json!("first"));
        assert!(e.request(json!({})).unwrap_err().contains("exited"));
        // The id counter keeps going, so the restarted fake's id 1 is out of order.
        assert!(e.request(json!({})).unwrap_err().contains("out of order"));
    }

    #[test]
    fn real_python_engine_answers_ping() {
        let config = EngineConfig::resolve(None, None);
        if !config.program.ends_with(".venv/bin/python") {
            eprintln!("skipped: no .venv in the repository");
            return;
        }
        let result = Engine::new(config).request(json!({"cmd": "ping"})).unwrap();
        assert_eq!(result, json!({"engine": "kizuki-vision", "methods": 12}));
    }

    #[test]
    fn invalid_json_and_missing_program_are_errors() {
        let e = fake(r#"while read -r l; do echo 'not json'; done"#);
        assert!(e.request(json!({})).unwrap_err().contains("invalid JSON"));
        let missing = Engine::new(EngineConfig {
            program: PathBuf::from("/no/such/python"),
            args: vec![],
            workdir: std::env::temp_dir(),
        });
        assert!(missing.request(json!({})).unwrap_err().contains("failed to start"));
    }
}
