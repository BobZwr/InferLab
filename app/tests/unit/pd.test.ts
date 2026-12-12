import { describe, expect, it } from "vitest";
import { createUiScene } from "../../src/catalog";
import { scanScene } from "../../src/core/engine";
import { searchPd } from "../../src/search/pd";

describe("pd search", () => {
  it("searches 1024-card budgets", () => {
    const scene = createUiScene();
    const p = scanScene({ ...scene, devices: [scene.pd.pDeviceId] }, { maxCandidates: 80 });
    const d = scanScene({ ...scene, devices: [scene.pd.dDeviceId] }, { maxCandidates: 80 });
    const started = Date.now();
    const result = searchPd(scene, p.candidates, d.candidates, {
      budget: 1024,
      step: 8,
      linkGBs: scene.pd.linkGBs,
      setupUs: scene.pd.setupUs,
      arrivalRps: scene.workload.arrivalRps,
      firstToken: scene.runtime.firstToken,
      slo: scene.slo,
      netEfficiency: 0.85,
    });
    console.log("pd ms", Date.now() - started, "candidates", result.candidates.length, "considered", result.considered);
    expect(result.candidates.length).toBeGreaterThan(0);
    expect(result.considered).toBeGreaterThan(0);
  }, 30000);
});
