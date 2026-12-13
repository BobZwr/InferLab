import { describe, expect, it } from "vitest";
import {
  createRealScene,
  createUiScene,
  declaredPrecisionFor,
  getDevice,
  getModel,
  getTopology,
  validateSceneCatalog,
} from "../../src/catalog";
import { registerCustomModel, removeCustomModel } from "../../src/catalog/custom";
import { importDevice } from "../../src/catalog/customHardware";
import { registerEfficiency } from "../../src/catalog/profiles";
import { estimateCandidate, scanScene } from "../../src/core/engine";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision } from "../../src/core/ir/shapes";
import { estimateMemory } from "../../src/core/schedule/memory";
import { searchPd } from "../../src/search/pd";
import { parseRequests } from "../../src/replay/parser";
import { buildReport } from "../../src/export/report";
import { getEfficiency } from "../../src/catalog";
import type { ModelSpec } from "../../src/schema/types";

describe("parallel layout is honored", () => {
  it("TP changes weights, shapes, memory and latency", () => {
    const scene = createRealScene();
    const one = estimateCandidate({
      scene,
      deviceId: "nvidia-h100-sxm-80gb",
      parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
    });
    const eight = estimateCandidate({
      scene,
      deviceId: "nvidia-h100-sxm-80gb",
      parallel: { tp: 8, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 8 },
    });
    expect(one.plan.usedCards).toBe(1);
    expect(eight.plan.usedCards).toBe(8);
    expect(one.peakBytes!).toBeGreaterThan(eight.peakBytes! * 3);
    expect(one.ttftS).not.toBe(eight.ttftS);

    const qUp = (candidate: typeof one) =>
      candidate.opCosts.find((op) => op.kind === "mla_q_up");
    expect(qUp(one)?.shape.N).toBe(64 * 512);
    expect(qUp(eight)?.shape.N).toBe(8 * 512);
  }, 30_000);

  it("scan grid produces different metrics for different parallels", () => {
    const scene = createUiScene();
    scene.devices = ["toy-chip-v1"];
    const result = scanScene(scene, {
      maxCandidates: 10,
      includeBaseline: false,
      grid: { tp: [1, 2], pp: [1], dp: [1], pcp: [1], dcp: [1], ep: [1], batch: [1] },
    });
    expect(result.candidates).toHaveLength(2);
    const peaks = new Set(result.candidates.map((candidate) => candidate.peakBytes));
    expect(peaks.size).toBe(2);
  });

  it("PP lowers per-GPU memory and estimates stages separately", () => {
    const scene = { ...createRealScene(), topologyId: "nvidia-cluster-1024" };
    const pp1 = estimateCandidate({
      scene,
      deviceId: "nvidia-h200-sxm-141gb",
      parallel: { tp: 8, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 32 },
    });
    const pp4 = estimateCandidate({
      scene,
      deviceId: "nvidia-h200-sxm-141gb",
      parallel: { tp: 8, pp: 4, dp: 4, pcp: 1, dcp: 1, ep: 32 },
    });
    expect(pp4.peakBytes!).toBeLessThan(pp1.peakBytes! * 0.5);

    const placement = buildPlacement(
      {
        ...scene,
        parallel: { tp: 8, pp: 4, dp: 4, pcp: 1, dcp: 1, ep: 32 },
      },
      getModel(scene.modelId)!,
      getDevice("nvidia-h200-sxm-141gb")!,
      getTopology(scene.topologyId)!,
      resolvePrecision(scene.precision, getDevice("nvidia-h200-sxm-141gb")!),
    );
    const memory = (stageIndex: number) =>
      estimateMemory({
        placement,
        phase: "D",
        batch: 1,
        residentTokens: 2304,
        tokensForOps: 1,
        commBytes: 0,
        expected: true,
        stageLayers: placement.layersPerStage[stageIndex],
        stageIndex,
        stageCount: placement.layersPerStage.length,
      });
    expect(memory(0).weightsBytes).toBeGreaterThan(memory(1).weightsBytes);
    expect(memory(3).weightsBytes).toBeGreaterThan(memory(1).weightsBytes);
  }, 30_000);
});

describe("candidate-aware KV sizing", () => {
  it("PD uses the candidate's TP for KV bytes", () => {
    const base = {
      ...createRealScene(),
      modelId: "qwen3.5-35b-a3b",
      precision: { w: "BF16", a: "BF16", q: "BF16", kv: "BF16", linear: "BF16", expert: "BF16" } as const,
      workload: { prompt: 2048, output: 128, batchPerReplica: 1, arrivalRps: 0 },
      parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
    };
    const candidate = estimateCandidate({
      scene: base,
      deviceId: "nvidia-h100-sxm-80gb",
      parallel: { tp: 8, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
    });
    const options = {
      budget: 64,
      step: 8,
      linkGBs: 100,
      setupUs: 10,
      arrivalRps: 0,
      firstToken: "P" as const,
      slo: base.slo,
    };
    const fromTp1Scene = searchPd(base, [candidate], [candidate], options);
    const fromTp8Scene = searchPd(
      { ...base, parallel: { tp: 8, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 } },
      [candidate],
      [candidate],
      options,
    );
    expect(fromTp1Scene.candidates[0].kvBytesPerRequest).toBe(
      fromTp8Scene.candidates[0].kvBytesPerRequest,
    );
    expect(fromTp1Scene.candidates[0].kvBytesPerRequest).toBeLessThan(50e6);
  }, 30_000);
});

describe("layer kind normalization", () => {
  it("uses the compiled tail-fill rule for short layerTypes", () => {
    const model: ModelSpec = {
      id: "custom-audit-shorttypes",
      name: "audit",
      revision: "audit",
      family: "audit",
      source: "audit",
      license: "audit",
      verified: false,
      support: "synthetic",
      numLayers: 4,
      hidden: 256,
      qHeads: 8,
      kvHeads: 2,
      headDim: 32,
      intermediate: 512,
      vocab: 2048,
      tieEmbedding: true,
      norm: "RMSNorm",
      activation: "SwiGLU",
      attention: "GQA",
      ffn: "moe",
      layerTypes: ["moe"],
      experts: 8,
      topK: 2,
      sharedExperts: 1,
      moeIntermediate: 256,
      window: null,
      mla: null,
      notes: [],
    };
    registerCustomModel(model);
    try {
      const scene = {
        ...createUiScene(),
        modelId: model.id,
        devices: ["toy-chip-v1"],
        parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      };
      const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
      for (const layer of [0, 1, 2, 3]) {
        const kinds = candidate.opCosts.filter((op) => op.layer === layer).map((op) => op.kind);
        expect(kinds, `layer ${layer}`).toContain("router");
      }
    } finally {
      removeCustomModel(model.id);
    }
  });

  it("keeps the shipped Qwen3.5-27B config dense", () => {
    const model = getModel("qwen3.5-27b")!;
    expect(model.ffn).toBe("dense");
    expect(model.layerTypes).toHaveLength(model.numLayers);
    expect(new Set(model.layerTypes)).toEqual(new Set(["dense"]));
  });
});

describe("entry-point precision", () => {
  it("uses the model's declared first option when switching models", () => {
    const fallback = getModel("deepseek-v4.1-flash")!.precisionOptions![0].precision;
    expect(declaredPrecisionFor(getModel("qwen3.5-27b"), fallback).w).toBe("BF16");
    expect(declaredPrecisionFor(getModel("deepseek-v4.1-flash"), fallback).w).toBe("FP8");
  });

  it("rejects a scene precision the model config does not declare", () => {
    const reasons = validateSceneCatalog({ ...createRealScene(), modelId: "qwen3.5-27b" });
    expect(reasons.map((item) => item.code)).toContain("E_PRECISION_NOT_DECLARED");
  });
});

describe("parallel validation", () => {
  it("rejects PP larger than the layer count", () => {
    const candidate = estimateCandidate({
      scene: createUiScene(),
      deviceId: "toy-chip-v1",
      parallel: { tp: 1, pp: 8, dp: 1, pcp: 1, dcp: 1, ep: 1 },
    });
    expect(candidate.status).toBe("INVALID");
    expect(candidate.reasons[0].path).toBe("parallel.pp");
  });
});

describe("import hardening", () => {
  it("rejects agentx compact rows that normalizeRow would reject", () => {
    const parsed = parseRequests(JSON.stringify([[0, 1.5, 2], [0, 2, 3]]));
    expect(parsed.format).toBe("agentx");
    expect(parsed.requests).toHaveLength(1);
    expect(parsed.issues).toHaveLength(1);
  });

  it("drops supported dtypes that have no peak instead of falling back to BF16", () => {
    const withoutPeak = importDevice({
      id: "audit-fp8-no-peak",
      memoryBytes: 32e9,
      denseFlops: 100e12,
      hbmBw: 1e12,
      supportedDtypes: ["BF16", "FP8"],
    });
    expect(withoutPeak.dtypePeak.FP8).toBeUndefined();
    expect(withoutPeak.supportedDtypes).not.toContain("FP8");
    expect(() =>
      importDevice({
        id: "audit-fp8-only",
        memoryBytes: 32e9,
        denseFlops: 100e12,
        hbmBw: 1e12,
        supportedDtypes: ["FP8"],
      }),
    ).toThrow();
  });

  it("does not let an imported efficiency profile overwrite a builtin", () => {
    expect(() =>
      registerEfficiency({ ...getEfficiency("assumed-v1"), id: "assumed-v1" }),
    ).toThrow();
  });
});

describe("report asset snapshot", () => {
  it("contains the fields that determine the estimate", () => {
    const scene = createRealScene();
    const candidate = estimateCandidate({ scene, deviceId: scene.devices[0] });
    const report = buildReport({
      runId: "audit",
      scene,
      sceneHash: candidate.sceneHash,
      candidates: [candidate],
      selected: candidate,
      rejected: [],
      coverage: null,
      searchSpace: "audit",
    });
    const assets = report.assets as Record<string, any>;
    expect(assets.model.layerTypes).toBeDefined();
    expect(assets.model.attentionLayerTypes ?? assets.model.attention).toBeDefined();
    expect(assets.devices[0].vectorFlops).toBeGreaterThan(0);
    expect(assets.devices[0].l2Bw).toBeGreaterThan(0);
    expect(assets.devices[0].dtypePeak.BF16).toBeGreaterThan(0);
    expect(assets.efficiency.vector).toBeGreaterThan(0);
    expect(assets.topology.intraBw).toBeGreaterThan(0);
  });
});
