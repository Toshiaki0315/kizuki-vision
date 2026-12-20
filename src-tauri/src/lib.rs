pub mod engine;
pub mod export;
pub mod setup;

use std::sync::Arc;

use tauri::Manager;

use engine::{Engine, EngineConfig};
use export::{ExportFile, Exports};
use serde_json::Value;
use setup::EnvStatus;

#[tauri::command]
fn health_check() -> &'static str {
    "Kizuki-Vision backend ready"
}

/// Forward one request to the Python engine. The (blocking) exchange runs on a
/// blocking thread, so a long fit neither blocks the UI nor other requests.
#[tauri::command]
async fn engine_request(
    engine: tauri::State<'_, Arc<Engine>>,
    payload: Value,
) -> Result<Value, String> {
    let engine = Arc::clone(engine.inner());
    tauri::async_runtime::spawn_blocking(move || engine.request(payload))
        .await
        .map_err(|e| format!("engine task failed: {e}"))?
}

/// Project root the engine runs in; the GUI lists datasets under `<root>/samples`.
#[tauri::command]
fn project_root(engine: tauri::State<'_, Arc<Engine>>) -> String {
    engine.config().workdir.to_string_lossy().into_owned()
}

/// Is the Python environment ready? If not, the GUI shows how to run the setup script.
#[tauri::command]
async fn environment_check(engine: tauri::State<'_, Arc<Engine>>) -> Result<EnvStatus, String> {
    let engine = Arc::clone(engine.inner());
    tauri::async_runtime::spawn_blocking(move || setup::check_environment(engine.config()))
        .await
        .map_err(|e| format!("environment check failed: {e}"))
}

/// How many engine requests run at the same time (the comparison batch size).
#[tauri::command]
fn engine_workers(engine: tauri::State<'_, Arc<Engine>>) -> usize {
    engine.workers()
}

/// Make a new export folder `<dir>/<name>` (suffixed when taken); returns its path.
#[tauri::command]
fn export_create(
    exports: tauri::State<'_, Exports>,
    dir: String,
    name: String,
) -> Result<String, String> {
    exports
        .create(std::path::Path::new(&dir), &name)
        .map(|p| p.to_string_lossy().into_owned())
}

/// Write new files into a folder made by `export_create`; returns how many were written.
#[tauri::command]
async fn export_write(
    exports: tauri::State<'_, Exports>,
    folder: String,
    files: Vec<ExportFile>,
) -> Result<usize, String> {
    exports.write(std::path::Path::new(&folder), &files)
}

/// Remove an unfinished export folder made by `export_create` (only what was written
/// into it); returns whether the folder itself is gone.
#[tauri::command]
async fn export_discard(
    exports: tauri::State<'_, Exports>,
    folder: String,
) -> Result<bool, String> {
    exports.discard(std::path::Path::new(&folder))
}

/// Show a folder made by `export_create` in Finder.
#[tauri::command]
async fn export_reveal(exports: tauri::State<'_, Exports>, folder: String) -> Result<(), String> {
    exports.reveal(std::path::Path::new(&folder))
}

/// The commands the GUI invokes, and the export state they share. The engine
/// (`Arc<Engine>`) is managed by the caller: `run` makes it once the resource
/// folder is known, tests hand in a stand-in.
pub fn with_commands<R: tauri::Runtime>(builder: tauri::Builder<R>) -> tauri::Builder<R> {
    builder
        .manage(Exports::default())
        .invoke_handler(tauri::generate_handler![
            health_check,
            environment_check,
            engine_request,
            project_root,
            engine_workers,
            export_create,
            export_write,
            export_discard,
            export_reveal
        ])
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // A packaged app (`make app`) carries its own engine in Resources/engine.
            let resources = app.path().resource_dir().ok();
            app.manage(Arc::new(Engine::new(EngineConfig::from_env(
                resources.as_deref(),
            ))));
            Ok(())
        });
    with_commands(builder)
        .run(tauri::generate_context!())
        .expect("error while running Kizuki-Vision");
}

#[cfg(test)]
mod tests {
    //! The commands as the GUI calls them (names and argument names included),
    //! through Tauri's IPC on a mock runtime.
    use super::*;
    use serde_json::json;
    use tauri::ipc::{CallbackFn, InvokeBody};
    use tauri::test::{get_ipc_response, mock_builder, mock_context, noop_assets, INVOKE_KEY};
    use tauri::webview::InvokeRequest;

    /// Answers each request line with ok and the request itself as the result.
    const ECHO: &str = r#"while IFS= read -r l; do id=$(printf '%s' "$l" | sed 's/.*"id":\([0-9]*\).*/\1/'); printf '{"id":%s,"ok":true,"result":%s}\n' "$id" "$l"; done"#;

    fn config(program: &str, args: &[&str], workers: usize) -> EngineConfig {
        EngineConfig {
            program: program.into(),
            args: args.iter().map(|a| a.to_string()).collect(),
            workdir: std::env::temp_dir(),
            workers,
            env: vec![],
            bundled: false,
        }
    }

    fn app(config: EngineConfig) -> tauri::WebviewWindow<tauri::test::MockRuntime> {
        let app = with_commands(mock_builder())
            .manage(Arc::new(Engine::new(config)))
            .build(mock_context(noop_assets()))
            .expect("mock app");
        tauri::WebviewWindowBuilder::new(&app, "main", Default::default())
            .build()
            .expect("mock window")
    }

    fn invoke(
        window: &tauri::WebviewWindow<tauri::test::MockRuntime>,
        cmd: &str,
        args: Value,
    ) -> Result<Value, Value> {
        get_ipc_response(
            window,
            InvokeRequest {
                cmd: cmd.into(),
                callback: CallbackFn(0),
                error: CallbackFn(1),
                url: "tauri://localhost".parse().unwrap(),
                body: InvokeBody::Json(args),
                headers: Default::default(),
                invoke_key: INVOKE_KEY.to_string(),
            },
        )
        .map(|b| b.deserialize::<Value>().unwrap())
    }

    #[test]
    fn reports_the_backend_the_root_and_the_workers() {
        let w = app(config("/bin/sh", &["-c", ECHO], 2));
        assert_eq!(
            invoke(&w, "health_check", json!({})),
            Ok(json!("Kizuki-Vision backend ready"))
        );
        let root = std::env::temp_dir().to_string_lossy().into_owned();
        assert_eq!(invoke(&w, "project_root", json!({})), Ok(json!(root)));
        assert_eq!(invoke(&w, "engine_workers", json!({})), Ok(json!(2)));
    }

    #[test]
    fn forwards_a_request_to_the_engine() {
        let w = app(config("/bin/sh", &["-c", ECHO], 1));
        let out = invoke(&w, "engine_request", json!({"payload": {"cmd": "ping"}})).unwrap();
        assert_eq!(out["cmd"], "ping");
        // A request without an object payload is refused before reaching the engine.
        assert!(invoke(&w, "engine_request", json!({"payload": 3})).is_err());
    }

    #[test]
    fn checks_the_environment_without_failing() {
        let w = app(config("/nonexistent/python", &[], 1));
        let status = invoke(&w, "environment_check", json!({})).unwrap();
        assert_eq!(status["ready"], false);
        assert_eq!(status["problem"], "no_python");
    }

    #[test]
    fn creates_writes_and_discards_an_export() {
        let w = app(config("/bin/sh", &["-c", ECHO], 1));
        let dir = std::env::temp_dir().join(format!("kizuki-lib-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let folder = invoke(
            &w,
            "export_create",
            json!({"dir": dir.to_string_lossy(), "name": "run"}),
        )
        .unwrap();
        let folder = folder.as_str().unwrap().to_string();
        assert!(folder.ends_with("run"));
        let files = json!([{"path": "a.csv", "text": "x"}, {"path": "b.png", "base64": "AAAA"}]);
        assert_eq!(
            invoke(
                &w,
                "export_write",
                json!({"folder": folder, "files": files})
            ),
            Ok(json!(2))
        );
        assert_eq!(
            std::fs::read_to_string(std::path::Path::new(&folder).join("a.csv")).unwrap(),
            "x"
        );
        assert_eq!(
            invoke(&w, "export_discard", json!({"folder": folder})),
            Ok(json!(true))
        );
        assert!(!std::path::Path::new(&folder).exists());
        // Only folders this session made can be written, discarded or shown.
        let elsewhere = dir.to_string_lossy();
        assert!(invoke(
            &w,
            "export_write",
            json!({"folder": elsewhere, "files": []})
        )
        .is_err());
        assert!(invoke(&w, "export_discard", json!({"folder": elsewhere})).is_err());
        assert!(invoke(&w, "export_reveal", json!({"folder": elsewhere})).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
