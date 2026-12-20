import type { MessageKey } from "./i18n";

/** How a verdict compares with the expected label taken from the file name (ok_* / ng_*). */
export type Label = "OK" | "NG";
export type Outcome = "hit" | "correct_ok" | "missed" | "false_alarm";

/** i18n key of the short wording shown for each outcome. */
export const OUTCOME_KEYS: Record<Outcome, MessageKey> = {
  hit: "outcomeHit",
  correct_ok: "outcomeCorrectOk",
  missed: "outcomeMissed",
  false_alarm: "outcomeFalseAlarm",
};

/** ``null`` when the image has no expected label. */
export function outcome(expected: Label | null, verdict: Label): Outcome | null {
  if (expected === null) return null;
  if (expected === "NG") return verdict === "NG" ? "hit" : "missed";
  return verdict === "OK" ? "correct_ok" : "false_alarm";
}

/** Whether the verdict agrees with the expected label. */
export function isCorrect(o: Outcome): boolean {
  return o === "hit" || o === "correct_ok";
}
