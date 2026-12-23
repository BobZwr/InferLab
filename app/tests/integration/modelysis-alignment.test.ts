import { describe, expect, it } from "vitest";
import { createRealScene, getDevice, getModel, getTopology } from "../../src/catalog";
import { estimateCandidate, expectedSpeculativeTokens } from "../../src/core/engine";
import { v41KvBreakdown, v41KvSlots } from "../../src/core/kv";
import { resolvePrecision } from "../../src/core/ir/shapes";
import { buildOpGraphIr } from "../../src/core/graph";
import { buildMemoryModuleRows } from "../../src/core/memoryModules";
import { speculativeFrontier, speculativeSweep } from "../../src/search/speculative";
import type { Parallel, Scene } from "../../src/schema/types";

function sceneFor(
  modelId: string,
  precisionId: string | null,
  parallel: Parallel,
  deviceId: string,
  extra: Partial<Scene> = {},
): Scene {
  const base = createRealScene();
  const model = getModel(modelId)!;
  const precision = precisionId
    ? model.precisionOptions!.find((option) => option.id === precisionId)!.precision
    : base.precision;
  return {
    ...base,
    modelId,
    devices: [deviceId],
    topologyId: "huawei-atlas-900-a3",
    precision,
    parallel,
    mode: "theory",
    efficiencyId: null,
    workload: { prompt: 4096, output: 1, batchPerReplica: 1, arrivalRps: 0 },
    runtime: {
      ...base.runtime,
      prefixTokens: 0,
      offloadTokens: 0,
      draftSteps: 0,
      draftAcceptance: 0,
      includeMtp: true,
      sparseKvInt8: false,
    },
    ...extra,
  };
}

const UNIT_TP: Parallel = { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 };

describe("modelysis alignment", () => {
  it("matches DeepSeek V4.1 decode FLOPs with and without DSpark", () => {
    const official = sceneFor("deepseek-v4.1-flash", "official-fp8-fp4", UNIT_TP, "nvidia-b200-sxm-192gb");
    const withMtp = estimateCandidate({ scene: official, deviceId: "nvidia-b200-sxm-192gb" });
    const noMtp = estimateCandidate({
      scene: { ...official, runtime: { ...official.runtime, includeMtp: false } },
      deviceId: "nvidia-b200-sxm-192gb",
    });
    const totalWith = withMtp.decodeFlopsBreakdown!.total;
    const totalWithout = noMtp.decodeFlopsBreakdown!.total;
    // modelysis: 51.18G with DSpark, 35.70G without (our softmax/residual extras are <0.1%).
    expect(totalWith / 1e9).toBeGreaterThan(50.9);
    expect(totalWith / 1e9).toBeLessThan(51.5);
    expect(totalWithout / 1e9).toBeGreaterThan(35.5);
    expect(totalWithout / 1e9).toBeLessThan(35.9);
    expect(withMtp.opCosts.some((op) => op.kind === "wq_a")).toBe(true);
    expect(withMtp.opCosts.some((op) => op.kind === "wo_a")).toBe(true);
    expect(withMtp.opCosts.some((op) => op.kind === "engram_wkv")).toBe(true);
    expect(withMtp.opCosts.some((op) => op.kind === "dspark_head")).toBe(true);
    expect(noMtp.opCosts.some((op) => op.kind === "dspark_head")).toBe(false);

    const w8a8 = sceneFor("deepseek-v4.1-flash", "w8a8-int8", UNIT_TP, "nvidia-h100-sxm-80gb");
    const w8 = estimateCandidate({ scene: w8a8, deviceId: "nvidia-h100-sxm-80gb" });
    expect(w8.decodeFlopsBreakdown!.total / 1e9).toBeGreaterThan(50.9);
    expect(w8.decodeFlopsBreakdown!.total / 1e9).toBeLessThan(51.5);
    expect(w8.opCosts.some((op) => op.kind === "engram_gate_unrotate")).toBe(true);
  }, 30000);

  it("matches V4.1 KV slot composition, sparse-KV INT8 and fallback weight ledgers", () => {
    const model = getModel("deepseek-v4.1-flash")!;
    const b200 = getDevice("nvidia-b200-sxm-192gb")!;
    const official = model.precisionOptions!.find((option) => option.id === "official-fp8-fp4")!.precision;
    const w8a8 = model.precisionOptions!.find((option) => option.id === "w8a8-int8")!.precision;
    const officialPrecision = resolvePrecision(official, b200);
    const w8a8Precision = resolvePrecision(w8a8, b200);

    expect(v41KvSlots(model, officialPrecision, false).persistentPerToken).toBe(890);
    expect(v41KvSlots(model, w8a8Precision, false).persistentPerToken).toBe(2885);
    expect(v41KvSlots(model, w8a8Precision, true).persistentPerToken).toBe(1765);

    const officialKv = v41KvBreakdown(model, officialPrecision, 4096, 4, true, false);
    expect(officialKv.totalBytes).toBe(26_337_280);
    expect(officialKv.persistentBytes).toBe(14_581_760);
    expect(officialKv.windowBytes).toBe(10_813_440);
    expect(officialKv.draftWindowBytes).toBe(811_008);
    expect(officialKv.hashStateBytes).toBe(131_072);

    const w8Kv = v41KvBreakdown(model, w8a8Precision, 4096, 4, true, false);
    expect(w8Kv.totalBytes).toBe(69_943_296);
    const sparseKv = v41KvBreakdown(model, w8a8Precision, 4096, 4, true, true);
    expect(sparseKv.totalBytes).toBe(51_593_216);
    expect(sparseKv.persistentBytes).toBe(28_917_760);

    // Weights: B200 FP4 ledger, H100 FP8 fallback ledger, W8A8 ledger.
    const parallel: Parallel = { tp: 4, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 16 };
    const b200Cand = estimateCandidate({
      scene: sceneFor("deepseek-v4.1-flash", "official-fp8-fp4", parallel, b200.id, {
        workload: { prompt: 4096, output: 1, batchPerReplica: 4, arrivalRps: 0 },
      }),
      deviceId: b200.id,
    });
    expect(b200Cand.peakBreakdown!.weightsBytes).toBe(38_280_009_225);
    const h100Cand = estimateCandidate({
      scene: sceneFor("deepseek-v4.1-flash", "official-fp8-fp4", parallel, "nvidia-h100-sxm-80gb", {
        workload: { prompt: 4096, output: 1, batchPerReplica: 4, arrivalRps: 0 },
      }),
      deviceId: "nvidia-h100-sxm-80gb",
    });
    expect(h100Cand.peakBreakdown!.weightsBytes).toBe(55_691_613_705);
    const w8Cand = estimateCandidate({
      scene: sceneFor("deepseek-v4.1-flash", "w8a8-int8", parallel, "nvidia-h100-sxm-80gb", {
        workload: { prompt: 4096, output: 1, batchPerReplica: 4, arrivalRps: 0 },
      }),
      deviceId: "nvidia-h100-sxm-80gb",
    });
    expect(w8Cand.peakBreakdown!.weightsBytes).toBe(57_709_375_980);
  }, 30000);

  it("matches Qwen3.5/Qwen4 FLOPs, GDN conv state and MTP toggles", () => {
    const qwen35 = sceneFor("qwen3.5-35b-a3b", "official-bf16", UNIT_TP, "nvidia-h100-sxm-80gb");
    const c35 = estimateCandidate({ scene: qwen35, deviceId: "nvidia-h100-sxm-80gb" });
    expect(c35.decodeFlopsBreakdown!.total / 1e9).toBeGreaterThan(6.82);
    expect(c35.decodeFlopsBreakdown!.total / 1e9).toBeLessThan(6.93);
    expect(c35.opCosts.some((op) => op.kind === "linear_z")).toBe(true);
    expect(c35.opCosts.some((op) => op.kind === "linear_conv")).toBe(true);
    expect(c35.opCosts.some((op) => op.kind === "mtp_fc")).toBe(true);
    const c35NoMtp = estimateCandidate({
      scene: { ...qwen35, runtime: { ...qwen35.runtime, includeMtp: false } },
      deviceId: "nvidia-h100-sxm-80gb",
    });
    expect(c35.opCosts.some((op) => op.kind === "mtp_fc")).toBe(true);
    expect(c35NoMtp.opCosts.some((op) => op.kind === "mtp_fc")).toBe(false);
    expect(c35.decodeFlopsBreakdown!.total - c35NoMtp.decodeFlopsBreakdown!.total).toBeGreaterThan(0.15e9);

    const qwen27 = sceneFor("qwen3.5-27b", "official-bf16", UNIT_TP, "nvidia-h100-sxm-80gb");
    const c27 = estimateCandidate({ scene: qwen27, deviceId: "nvidia-h100-sxm-80gb" });
    expect(c27.decodeFlopsBreakdown!.total / 1e9).toBeGreaterThan(53.8);
    expect(c27.decodeFlopsBreakdown!.total / 1e9).toBeLessThan(54.3);

    const qwen4 = sceneFor("qwen4-35b-a3b", "official-bf16", UNIT_TP, "nvidia-h100-sxm-80gb");
    const c4 = estimateCandidate({ scene: qwen4, deviceId: "nvidia-h100-sxm-80gb" });
    expect(c4.decodeFlopsBreakdown!.total / 1e9).toBeGreaterThan(7.2);
    expect(c4.decodeFlopsBreakdown!.total / 1e9).toBeLessThan(7.5);
    expect(c4.opCosts.some((op) => op.kind === "indexer_qk_proj")).toBe(true);
    expect(c4.opCosts.some((op) => op.kind === "hc_mix_down")).toBe(true);
    expect(c4.opCosts.some((op) => op.kind === "ple_key_proj")).toBe(true);
    expect(c4.opCosts.some((op) => op.kind === "ple_ngram_lookup")).toBe(true);

    // Qwen3.5-27B TP8: recurrent 18.87 MB + conv state 0.369 MB = 19.243 MB per seq.
    const qwen27Tp8 = sceneFor(
      "qwen3.5-27b",
      "official-bf16",
      { tp: 8, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      "nvidia-h100-sxm-80gb",
      { workload: { prompt: 4096, output: 1, batchPerReplica: 1, arrivalRps: 0 } },
    );
    const c27Tp8 = estimateCandidate({ scene: qwen27Tp8, deviceId: "nvidia-h100-sxm-80gb" });
    expect(c27Tp8.peakBreakdown!.linearStateBytes).toBe(19_243_008);
  }, 30000);

  it("supports chain-acceptance speculation and speculative Pareto sweeps", () => {
    expect(expectedSpeculativeTokens(3, 0.85)).toBeCloseTo(3.186625, 5);
    expect(expectedSpeculativeTokens(4, 0.5)).toBeCloseTo(1.9375, 5);
    expect(expectedSpeculativeTokens(4, 0)).toBe(1);

    const scene = sceneFor(
      "qwen3.5-27b",
      "official-bf16",
      UNIT_TP,
      "nvidia-h100-sxm-80gb",
      { workload: { prompt: 128, output: 16, batchPerReplica: 1, arrivalRps: 0 } },
    );
    const points = speculativeSweep(scene, {
      deviceId: "nvidia-h100-sxm-80gb",
      draftSteps: 3,
      acceptance: 0.85,
      batches: [1, 2, 4],
    });
    expect(points).toHaveLength(3);
    expect(points[0].tokensPerStep).toBeCloseTo(3.186625, 5);
    expect(points.every((point) => point.candidate.tpotS !== null)).toBe(true);
    const frontier = speculativeFrontier(points);
    expect(frontier.length).toBeGreaterThan(0);
    expect(frontier.length).toBeLessThanOrEqual(points.length);
  }, 30000);

  it("builds per-model-module capacity vs read rows with consistent weights", () => {
    const v41Model = getModel("deepseek-v4.1-flash")!;
    const v41 = sceneFor("deepseek-v4.1-flash", "official-fp8-fp4", UNIT_TP, "nvidia-b200-sxm-192gb");
    const c41 = estimateCandidate({ scene: v41, deviceId: "nvidia-b200-sxm-192gb" });
    const rows41 = buildMemoryModuleRows(c41, v41Model);
    const ids41 = rows41.map((row) => row.id);
    for (const id of ["attention", "moe", "embedding", "mtp", "vision", "engram", "other", "kv"]) {
      expect(ids41).toContain(id);
    }
    expect(rows41.some((row) => row.id === "total")).toBe(false);
    expect(rows41.find((row) => row.id === "attention")!.capacityBytes).toBeGreaterThan(0);
    expect(rows41.find((row) => row.id === "moe")!.capacityBytes).toBeGreaterThan(1e10);
    expect(rows41.find((row) => row.id === "engram")!.capacityBytes).toBeGreaterThan(1e10);
    expect(rows41.find((row) => row.id === "mtp")!.capacityBytes).toBeGreaterThan(0);
    const weightIds = new Set(["attention", "linear", "moe", "embedding", "mtp", "vision", "engram", "other"]);
    const weightsSum41 = rows41
      .filter((row) => weightIds.has(row.id))
      .reduce((sum, row) => sum + row.capacityBytes, 0);
    expect(weightsSum41).toBe(c41.peakBreakdown!.weightsBytes);
    expect(rows41.every((row) => row.capacityBytes >= 0 && row.readBytes >= 0)).toBe(true);

    const q4Model = getModel("qwen4-35b-a3b")!;
    const q4 = sceneFor("qwen4-35b-a3b", "official-bf16", UNIT_TP, "nvidia-h100-sxm-80gb");
    const c4 = estimateCandidate({ scene: q4, deviceId: "nvidia-h100-sxm-80gb" });
    const rows4 = buildMemoryModuleRows(c4, q4Model);
    const ids4 = rows4.map((row) => row.id);
    for (const id of ["attention", "linear", "moe", "embedding", "mtp", "vision", "engram", "other", "kv", "linear_state", "host"]) {
      expect(ids4).toContain(id);
    }
    const host = rows4.find((row) => row.id === "host")!;
    expect(host.capacityBytes).toBe(c4.peakBreakdown!.hostWeightBytes);
    expect(host.readBytes).toBeGreaterThan(0);
    const weightsSum4 = rows4
      .filter((row) => weightIds.has(row.id))
      .reduce((sum, row) => sum + row.capacityBytes, 0);
    expect(weightsSum4).toBe(c4.peakBreakdown!.weightsBytes);
    expect(rows4.find((row) => row.id === "attention")!.readBytes).toBeGreaterThan(0);
    expect(rows4.find((row) => row.id === "moe")!.readBytes).toBeGreaterThan(0);
  }, 30000);

  it("exports a DAG including new indexer/hyper/PLE/DSpark nodes", () => {
    const v41 = sceneFor("deepseek-v4.1-flash", "official-fp8-fp4", UNIT_TP, "nvidia-b200-sxm-192gb");
    const cand = estimateCandidate({ scene: v41, deviceId: "nvidia-b200-sxm-192gb" });
    const ir = buildOpGraphIr(cand);
    const nodes = ir.phases.D.nodes;
    const index = new Map(nodes.map((node, idx) => [node.id, idx]));
    expect(ir.graphKind).toBe("dependency-dag");
    expect(nodes.some((node) => node.kind === "engram_wkv")).toBe(true);
    expect(nodes.some((node) => node.kind === "dspark_head")).toBe(true);
    for (const edge of ir.phases.D.edges) {
      expect(index.get(edge.from)!).toBeLessThan(index.get(edge.to)!);
    }
    // Each DSpark head must depend on earlier draft-stage ops.
    const head = nodes.find((node) => node.kind === "dspark_head")!;
    expect(ir.phases.D.edges.some((edge) => edge.to === head.id)).toBe(true);

    const qwen4 = sceneFor("qwen4-35b-a3b", "official-bf16", UNIT_TP, "nvidia-h100-sxm-80gb");
    const q4 = estimateCandidate({ scene: qwen4, deviceId: "nvidia-h100-sxm-80gb" });
    const q4ir = buildOpGraphIr(q4);
    expect(q4ir.phases.D.nodes.some((node) => node.kind === "indexer_score")).toBe(true);
    expect(q4ir.phases.D.nodes.some((node) => node.kind === "hc_mix_down")).toBe(true);
    expect(q4ir.phases.D.nodes.some((node) => node.kind === "ple_ngram_lookup")).toBe(true);
  }, 30000);
});
