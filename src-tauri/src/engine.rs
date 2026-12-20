//! Bridge to the Python analysis engine (`python -m methods.gui_server`).
//!
//! Up to `workers` engine processes serve requests in parallel (the comparison
//! panel analyzes several methods at once). Each process is started lazily the
//! first time it is needed and kept alive, so fitted detectors stay cached; a
//! request always takes the lowest free process, so one-at-a-time interactive
//! use stays on the first one. Protocol: one JSON object per line on stdin, one
//! JSON answer per line on stdout. If a process dies, its next request starts a
//! fresh one.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use serde_json::{json, Value};

/// Engine processes used when `KIZUKI_ENGINE_WORKERS` is not set. Three was the
/// fastest on a 10-core Apple Silicon Mac; more processes fight over the cores.
pub const DEFAULT_WORKERS: usize = 3;
pub const MAX_WORKERS: usize = 8;

/// How to start the engine processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub workdir: PathBuf,
    /// Most engine processes run at the same time.
    pub workers: usize,
    /// Extra environment variables for the engine (set for the bundled one).
    pub env: Vec<(String, String)>,
    /// The engine shipped inside the app (`make app`), not a repository's `.venv`.
    pub bundled: bool,
}

/// Is `dir` an engine bundle made by `scripts/bundle_engine.sh`
/// (`python/bin/python3` and `methods/gui_server.py`)?
pub fn is_engine_bundle(dir: &Path) -> bool {
    dir.join("python/bin/python3").is_file() && dir.join("methods/gui_server.py").is_file()
}

impl EngineConfig {
    /// Resolve the project root and Python interpreter.
    ///
    /// `KIZUKI_ROOT` overrides the project root (default: the repository this
    /// binary was built from). `KIZUKI_PYTHON` overrides the interpreter
    /// (default: `<root>/.venv/bin/python`, made by `scripts/setup_python.sh`).
    /// There is no fallback to a system Python: when the venv is missing,
    /// `setup::check_environment` reports it and the GUI asks for the script.
    ///
    /// Without either override, an engine bundle (`bundled`: the app's
    /// `Resources/engine`, see `is_engine_bundle`) comes first: its own Python,
    /// packages, sample datasets and CNN weights (`TORCH_HOME`), so the app runs
    /// on a Mac without the repository.
    pub fn resolve(
        root_env: Option<String>,
        python_env: Option<String>,
        bundled: Option<&Path>,
    ) -> Self {
        if let (None, None, Some(dir)) = (&root_env, &python_env, bundled) {
            if is_engine_bundle(dir) {
                return Self {
                    program: dir.join("python/bin/python3"),
                    args: vec!["-m".into(), "methods.gui_server".into()],
                    workdir: dir.to_path_buf(),
                    workers: DEFAULT_WORKERS,
                    env: vec![
                        (
                            "TORCH_HOME".into(),
                            dir.join("torch").to_string_lossy().into_owned(),
                        ),
                        // Nothing from the user's own Python setup, and no .pyc
                        // written into the signed app (they are compiled in).
                        ("PYTHONNOUSERSITE".into(), "1".into()),
                        ("PYTHONDONTWRITEBYTECODE".into(), "1".into()),
                    ],
                    bundled: true,
                };
            }
        }
        let workdir = root_env
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".."));
        let program = python_env
            .map(PathBuf::from)
            .unwrap_or_else(|| workdir.join(".venv/bin/python"));
        Self {
            program,
            args: vec!["-m".into(), "methods.gui_server".into()],
            workdir,
            workers: DEFAULT_WORKERS,
            env: vec![],
            bundled: false,
        }
    }

    /// `KIZUKI_ENGINE_WORKERS`: a number from 1 to `MAX_WORKERS` (clamped);
    /// anything else means `DEFAULT_WORKERS`.
    pub fn resolve_workers(env: Option<String>) -> usize {
        env.and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(DEFAULT_WORKERS, |n| n.clamp(1, MAX_WORKERS))
    }

    /// `resources`: the app's resource folder, which holds `engine/` in a packaged app.
    pub fn from_env(resources: Option<&Path>) -> Self {
        let bundle = resources.map(|r| r.join("engine"));
        Self {
            workers: Self::resolve_workers(std::env::var("KIZUKI_ENGINE_WORKERS").ok()),
            ..Self::resolve(
                std::env::var("KIZUKI_ROOT").ok(),
                std::env::var("KIZUKI_PYTHON").ok(),
                bundle.as_deref(),
            )
        }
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
    next_id: AtomicU64,
    slots: Vec<Mutex<Option<Running>>>,
    busy: Mutex<Vec<bool>>,
    freed: Condvar,
}

/// A reserved slot; handing it back on drop wakes one waiting request.
struct Lease<'a> {
    engine: &'a Engine,
    index: usize,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Ok(mut busy) = self.engine.busy.lock() {
            busy[self.index] = false;
        }
        self.engine.freed.notify_one();
    }
}

impl Engine {
    pub fn new(config: EngineConfig) -> Self {
        let workers = config.workers.max(1);
        Self {
            config,
            next_id: AtomicU64::new(0),
            slots: (0..workers).map(|_| Mutex::new(None)).collect(),
            busy: Mutex::new(vec![false; workers]),
            freed: Condvar::new(),
        }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// How many requests can run at the same time.
    pub fn workers(&self) -> usize {
        self.slots.len()
    }

    /// Wait for the lowest-numbered free slot and reserve it.
    fn acquire(&self) -> Result<Lease<'_>, String> {
        let mut busy = self.busy.lock().map_err(|_| "engine lock poisoned")?;
        loop {
            if let Some(index) = busy.iter().position(|b| !b) {
                busy[index] = true;
                return Ok(Lease {
                    engine: self,
                    index,
                });
            }
            busy = self.freed.wait(busy).map_err(|_| "engine lock poisoned")?;
        }
    }

    fn spawn(&self) -> Result<Running, String> {
        let mut child = Command::new(&self.config.program)
            .args(&self.config.args)
            .current_dir(&self.config.workdir)
            .envs(self.config.env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to start engine {:?}: {e}", self.config.program))?;
        let stdin = child.stdin.take().ok_or("engine stdin unavailable")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("engine stdout unavailable")?);
        Ok(Running {
            child,
            stdin,
            stdout,
        })
    }

    /// Send one request (a JSON object) and return the engine's `result`.
    /// An engine answer with `ok: false` becomes `Err(error message)`.
    pub fn request(&self, mut payload: Value) -> Result<Value, String> {
        let obj = payload
            .as_object_mut()
            .ok_or("engine request must be a JSON object")?;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        obj.insert("id".into(), json!(id));
        let lease = self.acquire()?;
        let mut slot = self.slots[lease.index]
            .lock()
            .map_err(|_| "engine lock poisoned")?;
        if slot.is_none() {
            *slot = Some(self.spawn()?);
        }
        let answer = Self::exchange(slot.as_mut().expect("engine running"), &payload);
        if answer.is_err() {
            *slot = None; // drop (kills) the broken process; the next call restarts it
        }
        let answer = answer?;
        if answer.get("id") != Some(&json!(id)) {
            *slot = None;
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
        running
            .stdin
            .flush()
            .map_err(|e| format!("engine write failed: {e}"))?;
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
        fake_pool(script, 1)
    }

    const ECHO: &str = r#"while IFS= read -r l; do id=$(printf '%s' "$l" | sed 's/.*"id":\([0-9]*\).*/\1/'); printf '{"id":%s,"ok":true,"result":%s}\n' "$id" "$l"; done"#;

    #[test]
    fn resolve_uses_overrides() {
        let c = EngineConfig::resolve(Some("/proj".into()), Some("/usr/bin/py".into()), None);
        assert_eq!(c.workdir, PathBuf::from("/proj"));
        assert_eq!(c.program, PathBuf::from("/usr/bin/py"));
        assert_eq!(c.args, vec!["-m", "methods.gui_server"]);
    }

    #[test]
    fn resolve_points_at_the_venv_even_when_it_is_missing() {
        // No silent fallback to a system python3 without the packages.
        let c = EngineConfig::resolve(Some("/nonexistent-root".into()), None, None);
        assert_eq!(
            c.program,
            PathBuf::from("/nonexistent-root/.venv/bin/python")
        );
    }

    #[test]
    fn resolve_prefers_an_engine_bundle_unless_overridden() {
        let dir = std::env::temp_dir().join(format!("kizuki-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Not a bundle yet: the repository's venv as before.
        assert!(!EngineConfig::resolve(None, None, Some(&dir)).bundled);
        std::fs::create_dir_all(dir.join("python/bin")).unwrap();
        std::fs::create_dir_all(dir.join("methods")).unwrap();
        std::fs::write(dir.join("python/bin/python3"), "").unwrap();
        std::fs::write(dir.join("methods/gui_server.py"), "").unwrap();
        assert!(is_engine_bundle(&dir));

        let c = EngineConfig::resolve(None, None, Some(&dir));
        assert!(c.bundled);
        assert_eq!(c.workdir, dir);
        assert_eq!(c.program, dir.join("python/bin/python3"));
        assert_eq!(c.args, vec!["-m", "methods.gui_server"]);
        let torch_home = dir.join("torch").to_string_lossy().into_owned();
        assert!(c.env.contains(&("TORCH_HOME".into(), torch_home)));
        assert!(c
            .env
            .contains(&("PYTHONDONTWRITEBYTECODE".into(), "1".into())));

        // Either override means a developer's choice: the bundle is left alone.
        let root = EngineConfig::resolve(Some("/proj".into()), None, Some(&dir));
        assert!(!root.bundled && root.env.is_empty());
        assert_eq!(root.program, PathBuf::from("/proj/.venv/bin/python"));
        assert!(!EngineConfig::resolve(None, Some("/usr/bin/py".into()), Some(&dir)).bundled);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_engine_gets_the_extra_environment() {
        let e = Engine::new(EngineConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec![
                "-c".into(),
                r#"read line; printf '{"id":1,"ok":true,"result":"%s"}\n' "$KIZUKI_TEST_VALUE""#
                    .into(),
            ],
            workdir: std::env::temp_dir(),
            workers: 1,
            env: vec![("KIZUKI_TEST_VALUE".into(), "from-config".into())],
            bundled: false,
        });
        assert_eq!(
            e.request(json!({"cmd": "ping"})).unwrap(),
            json!("from-config")
        );
    }

    #[test]
    fn resolve_defaults_to_repository_venv() {
        let c = EngineConfig::resolve(None, None, None);
        assert!(c.workdir.join("methods").is_dir(), "{:?}", c.workdir);
        assert!(c.program.ends_with(".venv/bin/python"));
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
        // Depending on timing the dead process is noticed when writing or when reading.
        let err = e.request(json!({})).unwrap_err();
        assert!(
            err.contains("exited") || err.contains("write failed"),
            "{err}"
        );
        // The id counter keeps going, so the restarted fake's id 1 is out of order.
        assert!(e.request(json!({})).unwrap_err().contains("out of order"));
    }

    /// Like ECHO, but sleeps first and answers with its process id.
    const SLOW_PID: &str = r#"while IFS= read -r l; do sleep 0.4; id=$(printf '%s' "$l" | sed 's/.*"id":\([0-9]*\).*/\1/'); printf '{"id":%s,"ok":true,"result":%s}\n' "$id" "$$"; done"#;

    fn fake_pool(script: &str, workers: usize) -> Engine {
        Engine::new(EngineConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), script.into()],
            workdir: std::env::temp_dir(),
            workers,
            env: vec![],
            bundled: false,
        })
    }

    fn concurrent(e: &Engine, n: usize) -> (Vec<Value>, std::time::Duration) {
        let start = std::time::Instant::now();
        let answers = std::thread::scope(|s| {
            let handles: Vec<_> = (0..n)
                .map(|_| s.spawn(|| e.request(json!({"cmd": "x"})).unwrap()))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        (answers, start.elapsed())
    }

    fn distinct(values: &[Value]) -> usize {
        values
            .iter()
            .map(|v| v.to_string())
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    #[test]
    fn concurrent_requests_run_on_separate_engines() {
        let e = fake_pool(SLOW_PID, 3);
        let (pids, took) = concurrent(&e, 3);
        assert_eq!(distinct(&pids), 3);
        assert!(
            took < std::time::Duration::from_millis(1000),
            "took {took:?}"
        );
    }

    #[test]
    fn extra_requests_wait_for_a_free_engine() {
        let e = fake_pool(SLOW_PID, 2);
        let (pids, took) = concurrent(&e, 4);
        assert_eq!(pids.len(), 4);
        assert_eq!(distinct(&pids), 2);
        assert!(
            took >= std::time::Duration::from_millis(750),
            "took {took:?}"
        );
    }

    #[test]
    fn sequential_requests_reuse_the_first_engine() {
        // Interactive use stays on one process, so its fitted detectors stay cached.
        let e = fake_pool(SLOW_PID, 3);
        let a = e.request(json!({})).unwrap();
        let b = e.request(json!({})).unwrap();
        assert_eq!(a, b);
        assert_eq!(e.workers(), 3);
    }

    #[test]
    fn worker_count_comes_from_env_with_a_safe_default() {
        assert_eq!(
            EngineConfig::resolve(None, None, None).workers,
            DEFAULT_WORKERS
        );
        assert_eq!(EngineConfig::resolve_workers(Some("2".into())), 2);
        assert_eq!(EngineConfig::resolve_workers(Some("0".into())), 1);
        assert_eq!(
            EngineConfig::resolve_workers(Some("many".into())),
            DEFAULT_WORKERS
        );
        assert_eq!(
            EngineConfig::resolve_workers(Some("64".into())),
            MAX_WORKERS
        );
    }

    #[test]
    fn real_python_engine_answers_ping() {
        let config = EngineConfig::resolve(None, None, None);
        if !config.program.ends_with(".venv/bin/python") {
            // CI sets KIZUKI_REQUIRE_VENV so this test cannot pass by being skipped.
            assert!(
                std::env::var_os("KIZUKI_REQUIRE_VENV").is_none(),
                "no .venv in the repository"
            );
            eprintln!("skipped: no .venv in the repository");
            return;
        }
        let result = Engine::new(config).request(json!({"cmd": "ping"})).unwrap();
        assert_eq!(result, json!({"engine": "kizuki-vision", "methods": 14}));
    }

    #[test]
    fn invalid_json_and_missing_program_are_errors() {
        let e = fake(r#"while read -r l; do echo 'not json'; done"#);
        assert!(e.request(json!({})).unwrap_err().contains("invalid JSON"));
        let missing = Engine::new(EngineConfig {
            program: PathBuf::from("/no/such/python"),
            args: vec![],
            workdir: std::env::temp_dir(),
            workers: 1,
            env: vec![],
            bundled: false,
        });
        assert!(missing
            .request(json!({}))
            .unwrap_err()
            .contains("failed to start"));
    }
}
