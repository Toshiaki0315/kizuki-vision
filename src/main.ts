import ja from "./i18n/ja.json";
const root = document.getElementById("app");
if (root) {
  root.innerHTML = `<main style="font-family: -apple-system, sans-serif; padding: 24px;"><h1>${ja.appTitle}</h1><p>Preview image: <code>docs/gui_preview.png</code></p></main>`;
}
