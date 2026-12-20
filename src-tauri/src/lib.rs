pub mod engine;
pub mod setup;

use std::sync::Arc;

use engine::{Engine, EngineConfig};
use setup::EnvStatus;
use serde_json::Value;

#[tauri::command]
fn health_check() -> &'static str {
    "Kizuki-Vision backend ready"
}

/// Forward one request to the Python engine. The (blocking) exchange runs on a
/// blocking thread, so a long fit neither blocks the UI nor other requests.
#[tauri::command]
async fn engine_request(engine: tauri::State<'_, Arc<Engine>>, payload: Value) -> Result<Value, String> {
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
    tauri::async_runtime::spawn_blocking(move || {
        let config = engine.config();
        setup::check_environment(&config.program, &config.workdir)
    })
    .await
    .map_err(|e| format!("environment check failed: {e}"))
}

/// How many engine requests run at the same time (the comparison batch size).
#[tauri::command]
fn engine_workers(engine: tauri::State<'_, Arc<Engine>>) -> usize {
    engine.workers()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::new(Engine::new(EngineConfig::from_env())))
        .invoke_handler(tauri::generate_handler![
            health_check,
            environment_check,
            engine_request,
            project_root,
            engine_workers
        ])
        .run(tauri::generate_context!())
        .expect("error while running Kizuki-Vision");
}
