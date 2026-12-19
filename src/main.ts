import { invoke } from "@tauri-apps/api/core";
import { createEngine } from "./lib/engine";
import { t } from "./lib/i18n";
import { App } from "./ui/app";
import "./styles.css";

const root = document.getElementById("app")!;
if ("__TAURI_INTERNALS__" in window) {
  void new App(root, createEngine(invoke)).start();
} else {
  root.textContent = `${t("ja", "notInTauri")} / ${t("en", "notInTauri")}`;
}
