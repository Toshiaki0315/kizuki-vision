/** First-run check: is the Python environment for the analysis engine ready? */
import type { MessageKey } from "./i18n";

export type SetupProblem = "no_python" | "python_too_old" | "missing_packages" | "check_failed";

/** What the backend's `environment_check` returns (src-tauri/src/setup.rs). */
export interface EnvStatus {
  ready: boolean;
  problem: SetupProblem | null;
  python: string;
  python_version: string | null;
  min_python: string | null;
  missing: string[];
  detail: string;
  setup_command: string;
  /** The environment shipped inside the app: only reinstalling the app repairs it. */
  bundled?: boolean;
}

export interface SetupDescription {
  reason: { key: MessageKey; vars: Record<string, string> };
  /** Command for the user to run in Terminal; null for the app's own environment. */
  command: string | null;
  /** Error output worth showing, if any. */
  detail: string | null;
}

export function describeSetup(s: EnvStatus): SetupDescription {
  const reason = ((): SetupDescription["reason"] => {
    switch (s.problem) {
      case "no_python":
        return { key: "setupNoPython", vars: { python: s.python } };
      case "python_too_old":
        return { key: "setupTooOld", vars: { version: s.python_version ?? "?", min: s.min_python ?? "?" } };
      case "missing_packages":
        return { key: "setupMissing", vars: { packages: s.missing.join(", ") } };
      default:
        return { key: "setupCheckFailed", vars: {} };
    }
  })();
  const detail = s.problem === "check_failed" && s.detail ? s.detail : null;
  // Whatever the check printed helps when reporting a broken app.
  if (s.bundled) return { reason: { key: "setupBundledBroken", vars: {} }, command: null, detail: s.detail || null };
  return { reason, command: s.setup_command, detail };
}
