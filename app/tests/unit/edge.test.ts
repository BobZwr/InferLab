import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { createPinia, setActivePinia } from "pinia";
import smoke from "../fixtures/smoke.json";
import { parseScene, SceneValidationError } from "../../src/schema/scene";
import { estimateCandidate, scanScene } from "../../src/core/engine";
import { getDevice, createUiScene } from "../../src/catalog";
import { prefixHitTokens } from "../../src/core/cache";
import { useRunStore } from "../../src/stores/run";
import { simulateReplay } from "../../src/replay/simulator";
import type { RequestRecord } from "../../src/schema/types";
import { eplbScan } from "../../src/search/eplb";
import { storageBytes } from "../../src/core/ir/shapes";

describe("edge cases", () => {
  it("T04: prefix hit is block aligned", () => {
    expect(prefixHitTokens(101, 16)).toBe(96);
    expect(prefixHitTokens(0, 16)).toBe(0);
    expect(prefixHitTokens(15, 16)).toBe(0);
  });

  it("marks OOM with a deficit", () => {
    const scene = parseScene({ ...smoke, workload: { ...smoke.workload, prompt: 4096, batchPerReplica: 8 } });
    const tiny = { ...getDevice("toy-chip-v1")!, memoryBytes: 1_500_000 };
    const candidate = estimateCandidate({
      scene,
      deviceId: "toy-chip-v1",
      deviceOverride: tiny,
    });
    expect(candidate.status).toBe("OOM");
    expect(candidate.reasons[0].code).toBe("E_OOM");
    expect(candidate.peakBytes).toBeGreaterThan(tiny.memoryBytes);
  });

  it("charges D-first TTFT for handoff and first decode", () => {
    const pFirst = estimateCandidate({ scene: parseScene(smoke), deviceId: "toy-chip-v1" });
    const dFirst = estimateCandidate({
      scene: parseScene({
        ...smoke,
        runtime: { ...smoke.runtime, firstToken: "D" },
      }),
      deviceId: "toy-chip-v1",
    });
    expect(dFirst.serviceTtftS).not.toBeNull();
    expect(pFirst.serviceTtftS).not.toBeNull();
    expect(dFirst.serviceTtftS!).toBeGreaterThan(pFirst.serviceTtftS!);
  });

  it("T08: measured rows do not change the estimate", () => {
    setActivePinia(createPinia());
    const run = useRunStore();
    const scene = parseScene(smoke);
    const before = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    run.setMeasuredRows([
      {
        deviceId: "toy-chip-v1",
        revision: "x",
        driver: "x",
        backend: "x",
        opId: "gemm",
        shape: "M=1",
        dtype: "BF16",
        layout: "row",
        ranks: 1,
        warmup: 1,
        repeats: 1,
        statistic: "mean",
        deviceUs: 999,
        eagerUs: null,
        source: "test",
        date: "",
      },
    ]);
    const after = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    expect(after.ttftS).toBe(before.ttftS);
    expect(after.tpotS).toBe(before.tpotS);
    expect(after.peakBytes).toBe(before.peakBytes);
  });

  it("marks SLO_FAIL when the threshold is missed", () => {
    const scene = parseScene({
      ...smoke,
      slo: { ...smoke.slo, ttftP99Ms: 0.01 },
    });
    const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    expect(candidate.status).toBe("SLO_FAIL");
    expect(candidate.reasons.some((reason) => reason.code === "E_SLO_TTFT")).toBe(true);
  });

  it("returns UNKNOWN for a missing model", () => {
    const scene = parseScene({ ...smoke, modelId: "missing-model" });
    const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    expect(candidate.status).toBe("UNKNOWN");
    expect(candidate.reasons[0].code).toBe("E_UNKNOWN_MODEL");
  });

  it("D-first split includes handoff in TTFT", () => {
    const scene = parseScene(smoke);
    const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    const request: RequestRecord = {
      id: "r",
      arrivalMs: 0,
      inputTokens: 128,
      outputTokens: 4,
      prefixId: null,
      line: 1,
    };
    const pFirst = simulateReplay({ mode: "split", p: candidate, d: candidate }, [request], scene);
    const dFirst = simulateReplay(
      { mode: "split", p: candidate, d: candidate },
      [request],
      { ...scene, runtime: { ...scene.runtime, firstToken: "D" } },
    );
    expect(dFirst.ttft.p50).not.toBeNull();
    expect(pFirst.ttft.p50).not.toBeNull();
    expect(dFirst.ttft.p50!).toBeGreaterThan(pFirst.ttft.p50!);
  });

  it("T11: truncation is reported, not silently dropped", () => {
    const scene = createUiScene();
    const result = scanScene(scene, { maxCandidates: 5 });
    expect(result.coverage.attempted).toBe(5);
    expect(result.coverage.truncated).toBe(true);
    expect(result.candidates.length).toBeLessThanOrEqual(5);
  });

  it("T12: rejects a future schema version", () => {
    expect(() => parseScene({ ...smoke, schemaVersion: 99 })).toThrow(SceneValidationError);
  });

  it("MXFP4/MXFP8 block scales are included", () => {
    expect(storageBytes(32, "MXFP4")).toBe(17);
    expect(storageBytes(32, "FP4")).toBe(16);
    expect(storageBytes(32, "MXFP8")).toBe(33);
    expect(storageBytes(32, "FP8")).toBe(32);
  });

  it("EPLB computes drop ratio and imbalance", () => {
    const rows = eplbScan({
      tokens: 1000,
      experts: 8,
      topK: 2,
      capacityFactors: [0.75, 1],
      skews: [0, 0.6],
      expertWeightBytes: 1024,
    });
    expect(rows).toHaveLength(4);
    expect(rows[0].dropRatio).toBeGreaterThan(0.2);
    expect(rows[0].dropRatio).toBeLessThan(0.3);
    expect(rows[2].dropRatio).toBeGreaterThan(0);
    expect(rows[2].imbalance).toBeCloseTo(1.6);
  });

  it("runs the standalone reference and calibration tools", () => {
    const reference = execFileSync("node", ["tools/check-reference.mjs"], {
      encoding: "utf8",
    });
    expect(reference).toContain("12 reference checks passed");
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "estimator-cal-"));
    const input = path.join(dir, "samples.json");
    const output = path.join(dir, "efficiency.json");
    fs.writeFileSync(
      input,
      JSON.stringify({
        deviceId: "test",
        samples: [
          { id: "a", deviceUs: 10, computeUs: 8, hbmUs: 4, l2Us: 2, fixedUs: 1, split: "train" },
          { id: "b", deviceUs: 20, computeUs: 16, hbmUs: 8, l2Us: 4, fixedUs: 1, split: "train" },
          { id: "c", deviceUs: 12, computeUs: 9, hbmUs: 5, l2Us: 2, fixedUs: 1, split: "holdout" },
        ],
      }),
    );
    const stdout = execFileSync(
      "node",
      ["tools/calibrate.mjs", "--input", input, "--output", output, "--version", "test-v1"],
      { encoding: "utf8" },
    );
    expect(stdout).toContain("wrote");
    const profile = JSON.parse(fs.readFileSync(output, "utf8"));
    expect(profile.id).toBe("test-v1");
    expect(profile.compute).toBeGreaterThan(0);
    expect(profile.metrics.train.count).toBe(2);
    expect(profile.metrics.holdout.count).toBe(1);
  });
});
