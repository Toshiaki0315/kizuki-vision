import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { createEngine } from "./lib/engine";
import { t } from "./lib/i18n";
import { App } from "./ui/app";
import "./styles.css";

const root = document.getElementById("app")!;
if ("__TAURI_INTERNALS__" in window) {
  const pickFolder = async () => {
    const chosen = await open({ directory: true, multiple: false });
    return typeof chosen === "string" ? chosen : null;
  };
  void new App(root, createEngine(invoke), pickFolder).start();
} else {
  root.textContent = `${t("ja", "notInTauri")} / ${t("en", "notInTauri")}`;
}
