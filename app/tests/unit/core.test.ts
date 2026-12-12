import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { canonicalJson, sha256Hex } from "../../src/schema/hash";
import { parseScene } from "../../src/schema/scene";
import { estimateCandidate } from "../../src/core/engine";
import { estimateMemory } from "../../src/core/schedule/memory";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision } from "../../src/core/ir/shapes";
import { getDevice, getModel, getTopology } from "../../src/catalog";
import { gemmCost } from "../../src/core/cost/gemm";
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
  });
});
