// 4.0: the web motion layer (docs/motion.js) must reproduce the Python reference (apps/shared/motion-fixtures.json).
import { readFileSync } from "node:fs";
import { MotionExplainer, syntheticPatch, explain, isMicro, KEYS } from "../../docs/motion.js";
const fx = JSON.parse(readFileSync(new URL("../shared/motion-fixtures.json", import.meta.url), "utf8"));
if (JSON.stringify(fx.keys) !== JSON.stringify(KEYS)) throw new Error("region keys differ");
let worst = 0;
for (const [kind, want] of Object.entries(fx.cases)) {
  const m = new MotionExplainer(); let r;
  for (let f = 0; f < fx.frames; f++) r = m.update(syntheticPatch(kind, f), f / fx.fps);
  for (let i = 0; i < 12; i++) { if (!Number.isFinite(r.regions[i])) throw new Error("non-finite"); worst = Math.max(worst, Math.abs(r.regions[i] - want.regions[i])); }
  worst = Math.max(worst, Math.abs(r.head - want.head) / 10);
  console.log(kind, r.regions.map((v) => v.toFixed(3)).join(" "), "head", r.head.toFixed(3), explain(kind === "still" ? 6 : 3, "stable", r));
}
if (worst > 1e-4) throw new Error("motion layer differs from the Python reference: " + worst);
const still = new MotionExplainer(), mouth = new MotionExplainer(); let a, b;
for (let f = 0; f < 8; f++) { a = still.update(syntheticPatch("still", f), f / 15); b = mouth.update(syntheticPatch("subtle", f), f / 15); }
if (isMicro(6, "stable", a)) throw new Error("still face must not be micro");
const m2 = new MotionExplainer(); let c; for (let f = 0; f < 8; f++) c = m2.update(syntheticPatch("mouth", f), f / 15);
if (!isMicro(6, "stable", c)) throw new Error("local mouth motion on 平静 must be flagged 微动");
const t0 = performance.now(); const m3 = new MotionExplainer(); for (let f = 0; f < 200; f++) m3.update(syntheticPatch("mouth", f % 8), f / 15);
const synth = performance.now() - t0; const tp = performance.now(); for (let f = 0; f < 200; f++) syntheticPatch("mouth", f % 8); const gen = performance.now() - tp;
console.log("WEB_MOTION_MATCHES_REFERENCE max_abs_diff", worst.toExponential(2), "ms_per_frame", ((synth - gen) / 200).toFixed(3));
