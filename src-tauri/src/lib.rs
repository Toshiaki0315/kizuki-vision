pub mod engine;

use engine::{Engine, EngineConfig};
use serde_json::Value;

#[tauri::command]
fn health_check() -> &'static str {
    "Kizuki-Vision backend ready"
}

/// Forward one request to the Python engine. Runs on a worker thread so a long
/// fit does not block the UI.
#[tauri::command]
async fn engine_request(engine: tauri::State<'_, Engine>, payload: Value) -> Result<Value, String> {
    engine.request(payload)
}

/// Project root the engine runs in; the GUI lists datasets under `<root>/samples`.
#[tauri::command]
fn project_root(engine: tauri::State<'_, Engine>) -> String {
    engine.config().workdir.to_string_lossy().into_owned()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Engine::new(EngineConfig::from_env()))
        .invoke_handler(tauri::generate_handler![health_check, engine_request, project_root])
        .run(tauri::generate_context!())
        .expect("error while running Kizuki-Vision");
}
