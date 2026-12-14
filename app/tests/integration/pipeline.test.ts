import { describe, expect, it } from "vitest";
import { createUiScene, getDevice, getModel, getTopology } from "../../src/catalog";
import { estimateCandidate, scanScene } from "../../src/core/engine";
import { paretoFrontier, frontierPoint } from "../../src/search/frontier";
import { searchPd } from "../../src/search/pd";
import { buildReport, validateReport } from "../../src/export/report";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision } from "../../src/core/ir/shapes";
import type { TopologySpec } from "../../src/schema/types";
import { batchSensitivity, precisionSensitivity } from "../../src/search/sensitivity";

describe("integration", () => {
  it("scans, selects and builds a report", () => {
    const scene = createUiScene();
    const result = scanScene(scene, { maxCandidates: 24 });
    expect(result.coverage.considered).toBeGreaterThan(0);
    expect(result.candidates.length).toBeGreaterThan(0);
    const selected = result.candidates[0];
    expect(selected.opCosts.length).toBeGreaterThan(10);
    const report = buildReport({
      runId: "test",
      scene,
      sceneHash: selected.sceneHash,
      candidates: result.candidates,
      selected,
      rejected: result.rejected,
      coverage: result.coverage,
      searchSpace: result.coverage.grid,
    });
    expect(report.schemaVersion).toBe(1);
    expect(report.reportVersion).toBe(2);
    expect(typeof report.assetHash).toBe("string");
    expect(validateReport(report).errors).toEqual([]);
    expect((report.selected as Record<string, unknown>).opCosts).toBeTruthy();
    expect(typeof (report.selected as Record<string, unknown>).prefillMfu).toBe("number");
    expect(typeof (report.selected as Record<string, unknown>).decodeMbu).toBe("number");
    expect(JSON.stringify(report)).not.toContain("rawPrompt");
  });

  it("matches brute-force Pareto", () => {
    const scene = createUiScene();
    const result = scanScene(scene, { maxCandidates: 30 });
    const frontier = paretoFrontier(result.candidates, "D");
    const points = result.candidates
      .map((candidate) => frontierPoint(candidate, "D"))
      .filter((point): point is NonNullable<typeof point> => point !== null);
    for (const candidate of frontier) {
      const point = frontierPoint(candidate, "D")!;
      for (const other of points) {
        if (other.candidate.id === candidate.id) continue;
        const dominated =
          point.x <= other.x &&
          point.y <= other.y &&
          (point.x < other.x || point.y < other.y);
        expect(dominated, `${candidate.id} dominated`).toBe(false);
      }
    }
  });

  it("searches PD budgets from scanned pools", () => {
    const scene = createUiScene();
    const p = scanScene({ ...scene, devices: ["toy-chip-v2"] }, { maxCandidates: 30 }).candidates;
    const d = scanScene({ ...scene, devices: ["toy-chip-v1"] }, { maxCandidates: 30 }).candidates;
    const result = searchPd(scene, p, d, {
      budget: 64,
      step: 8,
      linkGBs: 100,
      setupUs: 10,
      arrivalRps: 2,
      firstToken: "P",
      slo: scene.slo,
    });
    expect(result.considered).toBeGreaterThan(0);
    expect(result.candidates.length).toBeGreaterThan(0);
    expect(result.candidates[0].q).not.toBeNull();
  });

  it("returns UNSUPPORTED for cross-domain without inter spec", () => {
    const scene = createUiScene();
    const topology: TopologySpec = {
      id: "no-inter",
      name: "no-inter",
      cards: 64,
      cardsPerDomain: 8,
      intraBw: 100e9,
      intraStartupS: 2e-6,
      interBw: null,
      interStartupS: null,
      verified: false,
      source: "test",
    };
    scene.modelId = "toy-dense-v1";
    const model = getModel(scene.modelId)!;
    const device = getDevice("toy-chip-v1")!;
    const precision = resolvePrecision(scene.precision, device);
    scene.parallel = { tp: 4, pp: 2, dp: 2, pcp: 1, dcp: 1, ep: 1 };
    expect(() =>
      buildPlacement(scene, model, device, topology, precision),
    ).not.toThrow();
    const candidate = estimateCandidate({
      scene,
      deviceId: "toy-chip-v1",
      topologyOverride: topology,
    });
    expect(candidate.status).toBe("UNSUPPORTED");
    expect(candidate.reasons[0].code).toBe("E_UNSUPPORTED_CROSS_DOMAIN");
  });

  it("respects a restricted scan grid", () => {
    const scene = createUiScene();
    scene.devices = ["toy-chip-v1"];
    const result = scanScene(scene, {
      maxCandidates: 50,
      includeBaseline: false,
      grid: { tp: [1], pp: [1], dp: [1], pcp: [1], dcp: [1], ep: [1], batch: [1] },
    });
    expect(result.candidates.length).toBeGreaterThan(0);
    for (const candidate of result.candidates) {
      expect(candidate.plan.parallel).toMatchObject({ tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 });
      expect(candidate.plan.batchPerReplica).toBe(1);
    }
  });

  it("adds batch and model-config precision sensitivity rows", () => {
    const scene = createUiScene();
    const batch = batchSensitivity(scene, "toy-chip-v1", [1, 4, 16]);
    expect(batch).toHaveLength(3);
    expect(batch[0].metric).toBe("batch");
    const precision = precisionSensitivity(scene, "toy-chip-v1");
    expect(precision).toHaveLength(1);
    expect(precision[0].metric).toBe("precision");
    expect(precision[0].label).toBe("BF16（默认）");
  });

  it("keys topology lookup from the scene", () => {
    const scene = createUiScene();
    expect(getTopology(scene.topologyId)?.cards).toBe(1024);
  });
});
