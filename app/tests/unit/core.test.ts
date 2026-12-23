import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { canonicalJson, sha256Hex } from "../../src/schema/hash";
import { parseScene } from "../../src/schema/scene";
import { estimateCandidate, solveMaxBatchForTpot } from "../../src/core/engine";
import { buildOpGraphIr } from "../../src/core/graph";
import { estimateMemory } from "../../src/core/schedule/memory";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision, storageBytes } from "../../src/core/ir/shapes";
import { getDevice, getModel, getTopology } from "../../src/catalog";
import { gemmCost } from "../../src/core/cost/gemm";
import { attentionCost } from "../../src/core/cost/attention";
import { opMbu, opMfu } from "../../src/core/metrics";
import { EFFICIENCIES } from "../../src/catalog/profiles";

describe("hash", () => {
  it("matches known SHA-256 vectors", () => {
    expect(sha256Hex("")).toBe(
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    expect(sha256Hex("abc")).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
  });
  it("sorts object keys and preserves array order", () => {
    expect(canonicalJson({ b: 2, a: [3, 1], c: { y: 1, x: 2 } })).toBe(
      '{"a":[3,1],"b":2,"c":{"x":2,"y":1}}',
    );
  });
});

describe("smoke scene", () => {
  const scene = parseScene(smoke);
  const model = getModel(scene.modelId)!;
  const device = getDevice("toy-chip-v1")!;
  const topology = getTopology("toy-topology-v1")!;
  const precision = resolvePrecision(scene.precision, device);

  it("compiles placement and KV fixture", () => {
    const placement = buildPlacement(scene, model, device, topology, precision);
    expect(placement.world).toBe(2);
    const memory = estimateMemory({
      placement,
      phase: "P",
      batch: 2,
      residentTokens: 128,
      tokensForOps: 2 * 128,
      commBytes: 0,
      expected: false,
      stageLayers: [0, 1],
    });
    expect(memory.kvBytes).toBe(65536);
    expect(memory.peakPhase).toBe("P");
  });

  it("computes the T01 GEMM reference", () => {
    const placement = buildPlacement(scene, model, device, topology, precision);
    const op = gemmCost(
      {
        device,
        topology,
        precision,
        efficiency: EFFICIENCIES["theory-v1"],
        mode: "theory",
        phase: "P",
        rank: 0,
        layer: 0,
      },
      { id: "test", M: 128, N: 128, K: 128, G: 1 },
    );
    expect(op.flops).toBe(4194304);
    expect(op.hbmBytes).toBe(98304);
    expect(Number((op.flops / op.hbmBytes).toFixed(2))).toBe(42.67);
    expect(op.computeS).toBeCloseTo(4194304 / 10e12, 12);
    expect(op.durationS).toBeCloseTo(1.5e-6 + 4194304 / 10e12, 12);
    expect(opMfu(device, op)).toBeCloseTo(4194304 / (10e12 * op.durationS), 6);
    expect(opMbu(device, op)).toBeCloseTo(98304 / (500e9 * op.durationS), 6);
  });

  it("does not double-count the group factor in grouped GEMM L2 traffic", () => {
    const ctx = {
      device,
      topology,
      precision,
      efficiency: EFFICIENCIES["theory-v1"],
      mode: "theory" as const,
      phase: "P" as const,
      rank: 0,
      layer: 0,
    };
    const one = gemmCost(ctx, { id: "g1", M: 32, N: 1024, K: 128, G: 1 });
    const two = gemmCost(ctx, { id: "g2", M: 32, N: 1024, K: 128, G: 2 });
    expect(two.l2Bytes).toBeCloseTo(one.l2Bytes * 2, 6);
  });

  it("charges unique KV bytes once in attention HBM traffic", () => {
    const ctx = {
      device,
      topology,
      precision,
      efficiency: EFFICIENCIES["theory-v1"],
      mode: "theory" as const,
      phase: "P" as const,
      rank: 0,
      layer: 0,
    };
    const Lq = 256;
    const Lkv = 256;
    const Hq = 4;
    const Hkv = 1;
    const dq = 16;
    const dv = 16;
    const op = attentionCost(ctx, {
      id: "attn",
      A: 256 * 256 / 2,
      Lq,
      Lkv,
      Hq,
      Hkv,
      dq,
      dv,
      batch: 1,
    });
    const qBytes = storageBytes(Lq * Hq * dq, precision.activation.storage);
    const kvBytes = storageBytes(Lkv * Hkv * (dq + dv), precision.kv.storage);
    const outBytes = storageBytes(Lq * Hq * dv, precision.activation.storage);
    expect(op.hbmBytes).toBe(qBytes + kvBytes + outBytes);
  });

  it("applies chain-acceptance speculation and KV offload as runtime models", () => {
    const base = parseScene(smoke);
    const qwen = getModel("qwen3.5-27b")!;
    const qwenScene = {
      ...base,
      modelId: "qwen3.5-27b",
      devices: ["nvidia-h100-sxm-80gb"],
      topologyId: "nvidia-cluster-1024",
      mode: "theory" as const,
      efficiencyId: null,
      precision: qwen.precisionOptions![0].precision,
      parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      workload: { prompt: 128, output: 16, batchPerReplica: 1, arrivalRps: 0 },
      runtime: {
        ...base.runtime,
        prefixTokens: 0,
        draftSteps: 0,
        draftAcceptance: 0,
        includeMtp: true,
        sparseKvInt8: false,
      },
    };
    const baseCandidate = estimateCandidate({
      scene: qwenScene,
      deviceId: "nvidia-h100-sxm-80gb",
    });
    const speculative = estimateCandidate({
      scene: {
        ...qwenScene,
        runtime: { ...qwenScene.runtime, draftSteps: 4, draftAcceptance: 0.5 },
      },
      deviceId: "nvidia-h100-sxm-80gb",
    });
    expect(speculative.tpotS!).toBeLessThan(baseCandidate.tpotS!);
    expect(speculative.outputTps!).toBeGreaterThan(baseCandidate.outputTps!);
    // includeMtp=false drops MTP ops/KV but keeps weight capacity.
    const withoutMtp = estimateCandidate({
      scene: {
        ...qwenScene,
        runtime: { ...qwenScene.runtime, includeMtp: false },
      },
      deviceId: "nvidia-h100-sxm-80gb",
    });
    expect(withoutMtp.peakBreakdown!.kvBytes).toBeLessThan(
      baseCandidate.peakBreakdown!.kvBytes,
    );
    expect(withoutMtp.opCosts.some((op) => op.layer >= qwen.numLayers)).toBe(false);

    const offloaded = estimateCandidate({
      scene: { ...base, runtime: { ...base.runtime, offloadTokens: 64 } },
      deviceId: "toy-chip-v1",
    });
    const baseToy = estimateCandidate({ scene: base, deviceId: "toy-chip-v1" });
    expect(offloaded.peakBytes!).toBeLessThanOrEqual(baseToy.peakBytes!);
    expect(offloaded.tpotS!).toBeGreaterThanOrEqual(baseToy.tpotS!);
  });

  it("produces an estimate for the smoke scene", () => {
    const candidate = estimateCandidate({
      scene,
      deviceId: "toy-chip-v1",
      sceneHash: "smoke",
    });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.peakBytes).not.toBeNull();
    expect(candidate.opCosts.length).toBeGreaterThan(10);
    expect(candidate.ttftS).not.toBeNull();
    expect(candidate.tpotS).not.toBeNull();
    expect(candidate.plan.usedCards).toBe(2);
    expect(candidate.prefillMfu).not.toBeNull();
    expect(candidate.prefillMfu!).toBeGreaterThan(0);
    expect(candidate.decodeMbu).not.toBeNull();
    expect(candidate.decodeMbu!).toBeGreaterThan(0);
    expect(candidate.prefillMcu).not.toBeNull();
    expect(candidate.decodeMcu).not.toBeNull();
    expect(candidate.decodeCbu).not.toBeNull();
    expect(candidate.decodeComputeIntensity).not.toBeNull();
    expect(candidate.decodeFlopsPerCapacity).not.toBeNull();
    expect(candidate.decodeFlopsPerCapacityS).not.toBeNull();
    expect(candidate.decodeBandwidthPerCapacity).not.toBeNull();
    expect(candidate.decodeBandwidthPerCapacityS).not.toBeNull();
    expect(candidate.decodeFlopsPerComm).not.toBeNull();
    expect(candidate.decodeFp8EquivalentFlops).not.toBeNull();
    expect(candidate.decodeFp8EquivalentFlops!).toBeGreaterThan(0);
    expect(candidate.decodeInt8EquivalentFlops).not.toBeNull();
    expect(candidate.systemPeakBytes).toBe(candidate.peakBytes! * candidate.cards);
    const breakdown = candidate.decodeFlopsBreakdown!;
    expect(breakdown).not.toBeNull();
    expect(
      breakdown.attention + breakdown.moe + breakdown.ffn + breakdown.head + breakdown.other,
    ).toBeCloseTo(breakdown.total, 6);
    expect(candidate.opCosts.some((op) => op.kind === "lm_head_allgather")).toBe(true);
  });

  it("exports a dependency DAG as graph IR", () => {
    const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });
    const ir = buildOpGraphIr(candidate);
    expect(ir.irVersion).toBe("2.0");
    expect(ir.graphKind).toBe("dependency-dag");
    const decodeOps = candidate.opCosts.filter((op) => op.phase === "D");
    expect(ir.phases.D.nodes).toHaveLength(decodeOps.length);
    expect(ir.phases.D.edges.length).toBeGreaterThan(0);
    const ids = new Set(ir.phases.D.nodes.map((node) => node.id));
    for (const edge of ir.phases.D.edges) {
      expect(ids.has(edge.from)).toBe(true);
      expect(ids.has(edge.to)).toBe(true);
      expect(["data", "comm", "control"]).toContain(edge.kind);
    }
    expect(ir.phases.D.edges.some((edge) => edge.kind === "data")).toBe(true);
    // Independent projections should branch from the same input instead of a pure chain.
    const qProj = ir.phases.D.nodes.find((node) => node.kind === "q_proj");
    const kvProj = ir.phases.D.nodes.find((node) => node.kind === "kv_proj");
    expect(qProj && kvProj).toBeTruthy();
    const qDeps = ir.phases.D.edges.filter((edge) => edge.to === qProj!.id).map((edge) => edge.from);
    const kvDeps = ir.phases.D.edges.filter((edge) => edge.to === kvProj!.id).map((edge) => edge.from);
    expect(qDeps).toEqual(kvDeps);
    expect(ir.phases.D.nodes[0].phase).toBe("D");
  });

  it("solves the maximum batch under a TPOT target", () => {
    const result = solveMaxBatchForTpot({
      scene,
      deviceId: "toy-chip-v1",
      targetTpotMs: 1000,
      maxBatch: 16,
    });
    expect(result).not.toBeNull();
    expect(result!.batch).toBeGreaterThanOrEqual(1);
    expect(result!.candidate.tpotS! * 1000).toBeLessThanOrEqual(1000);
    expect(result!.evaluated).toBeGreaterThan(0);
  });
});
