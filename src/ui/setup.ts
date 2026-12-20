/** The first-run screen shown instead of the main window while Python is not ready. */
import { describeSetup, type EnvStatus } from "../lib/setup";
import { h } from "./dom";
import type { Tr } from "./parts";

export interface SetupState {
  status: EnvStatus;
  /** A re-check is running. */
  checking: boolean;
  /** At least one re-check has found it still not ready. */
  retried: boolean;
}

/** Why Python is not ready, the command to run (with a copy button) and a re-check button. */
export function setupMain(t: Tr, setup: SetupState, onRecheck: () => void): HTMLElement {
  const d = describeSetup(setup.status);
  const copy = h("button", { class: "small" }, t("setupCopy"));
  copy.addEventListener("click", () => {
    void navigator.clipboard.writeText(d.command ?? "").then(() => (copy.textContent = t("setupCopied")));
  });
  const recheck = h(
    "button",
    { class: "action", disabled: setup.checking, onclick: onRecheck },
    setup.checking ? t("setupChecking") : t("setupRecheck"),
  );
  return h(
    "main",
    { class: "setup" },
    h(
      "section",
      { class: "panel setup-card" },
      h("h2", {}, t("setupTitle")),
      h("p", { class: "setup-reason" }, t(d.reason.key, d.reason.vars)),
      d.command === null ? null : h("p", {}, t("setupHowTo")),
      d.command === null ? null : h("div", { class: "setup-command" }, h("code", {}, d.command), copy),
      d.detail ? h("details", {}, h("summary", {}, t("setupDetail")), h("pre", { class: "setup-detail" }, d.detail)) : null,
      setup.retried && !setup.checking && d.command !== null ? h("p", { class: "notice" }, t("setupStillNotReady")) : null,
      h("div", { class: "setup-actions" }, recheck),
    ),
  );
}
