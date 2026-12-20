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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // A packaged app (`make app`) carries its own engine in Resources/engine.
            let resources = app.path().resource_dir().ok();
            app.manage(Arc::new(Engine::new(EngineConfig::from_env(
                resources.as_deref(),
            ))));
            Ok(())
        })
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
        .run(tauri::generate_context!())
        .expect("error while running Kizuki-Vision");
}
