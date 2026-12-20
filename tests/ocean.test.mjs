import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";
import { load } from "./read-model.mjs";
const lab = load();
const summary = JSON.parse(
  fs.readFileSync(new URL("../docs/summary.json", import.meta.url)),
);
const close = (a, b, tol = 1e-8) =>
  assert.ok(Math.abs(a - b) < tol, "Expected " + a + " close to " + b);

test("all held-out weeks reproduce the five placement strategies", () => {
  for (const name of [
    "integrated",
    "even_16",
    "uncertainty",
    "farthest",
    "monthly",
  ]) {
    let mse = 0;
    for (let i = 0; i < lab.dates.length; i++) {
      const layout =
        name === "monthly"
          ? lab.layouts.monthly[lab.months[i]]
          : lab.layouts[name];
      const result = lab.replay(i, layout.slice(0, 16));
      mse += result.rmse ** 2;
      assert.ok(result.sd.every((v) => v > 0));
    }
    close(
      Math.sqrt(mse / lab.dates.length),
      summary.layouts["16"][name === "even_16" ? "even" : name],
    );
  }
});

test("the observed sequence changes neither mean nor uncertainty", () => {
  const ids = lab.layouts.integrated.slice(0, 16);
  const a = lab.replay(24, ids);
  const b = lab.replay(24, ids.reverse());
  a.estimate.forEach((v, i) => close(v, b.estimate[i], 1e-10));
  a.sd.forEach((v, i) => close(v, b.sd[i], 1e-10));
});

test("empty layout equals climatology and incorrect inputs fail early", () => {
  const a = lab.replay(115, []);
  close(a.rmse, a.baseline);
  assert.throws(() => lab.replay(-1, []));
  assert.throws(() => lab.replay(200, [2, 2]));
  assert.throws(() => lab.replay(200, [640]));
});

test("greedy monthly layouts match online recommendations", async () => {
  for (const month of [0, 4, 9]) {
    const layout = lab.layouts.monthly[month];
    for (const n of [0, 8, 16]) {
      const { site, gain } = await lab.suggest(month, layout.slice(0, n));
      assert.equal(site, layout[n]);
      assert.ok(gain > 0);
    }
  }
});
