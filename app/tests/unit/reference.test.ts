import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { parseScene } from "../../src/schema/scene";
import { createUiScene, getDevice, getModel, getTopology } from "../../src/catalog";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision } from "../../src/core/ir/shapes";
import { effectivePairs } from "../../src/core/ir/pairs";
import { pipelineTime } from "../../src/core/schedule/timeline";
import { pdCapacity, pdExample } from "../../src/search/pd";
import { intervalsFromEmissions, percentiles, tpot, ttft } from "../../src/replay/statistics";
import { estimateCandidate } from "../../src/core/engine";
import { paretoFrontier, frontierPoint } from "../../src/search/frontier";

describe("reference fixtures", () => {
  it("T03: builds 16 cards and rejects DCP=3", () => {
    const scene = createUiScene();
    scene.parallel = { tp: 4, pp: 2, dp: 2, pcp: 1, dcp: 2, ep: 8 };
    const model = getModel(scene.modelId)!;
    const device = getDevice("toy-chip-v2")!;
    const topology = getTopology(scene.topologyId)!;
    const precision = resolvePrecision(scene.precision, device);
    const placement = buildPlacement(scene, model, device, topology, precision);
    expect(placement.world).toBe(16);
    expect(placement.layersPerStage).toEqual([
      [0, 1],
      [2, 3],
    ]);
    expect(() =>
      buildPlacement(
        { ...scene, parallel: { ...scene.parallel, dcp: 3 } },
        model,
        device,
        topology,
        precision,
      ),
    ).toThrowError(/DCP=3/);
  });

  it("T05: four micro-batches over 3+5 ms stages take 23 ms", () => {
    expect(pipelineTime([0.003, 0.005], 1)).toBeCloseTo(0.008);
    expect(pipelineTime([0.003, 0.005], 4)).toBeCloseTo(0.023);
  });

  it("T06: P-limited capacity is 16 req/s at target 20", () => {
    const result = pdCapacity({ qp: 16, qd: 32, qkv: 25, targetRps: 20 });
    expect(result.q).toBe(16);
    expect(result.bottleneck).toBe("P");
    expect(result.stable).toBe(false);
  });

  it("PD example: best split is P=680, D=344, q=21.25", () => {
    const { best } = pdExample();
    expect(best.p).toBe(680);
    expect(best.d).toBe(344);
    expect(best.q).toBe(21.25);
    expect(best.bottleneck).toBe("P");
  });

  it("T07: causal 4 split 2+2 keeps 10 pairs", () => {
    expect(effectivePairs(4, 0, null)).toBe(10);
    expect(effectivePairs(2, 0, null) + effectivePairs(2, 2, null)).toBe(10);
  });

  it("T09: TTFT/ITL/TPOT/E2E from timestamps", () => {
    const emissions = [10, 14, 20];
    expect(ttft(0, emissions[0])).toBe(10);
    expect(intervalsFromEmissions(emissions)).toEqual([4, 6]);
    expect(tpot(emissions[0], emissions.at(-1)!, 3)).toBe(5);
    expect(emissions.at(-1)! - 0).toBe(20);
    expect(percentiles([4, 6]).p99).toBe(6);
  });

  it("T10: theory is not slower than expected", () => {
    const theory = estimateCandidate({ scene: parseScene(smoke), deviceId: "toy-chip-v1" });
    const expectedScene = { ...parseScene(smoke), mode: "expected" as const, efficiencyId: "assumed-v1" };
    const expected = estimateCandidate({ scene: expectedScene, deviceId: "toy-chip-v1" });
    expect(theory.serviceTtftS).not.toBeNull();
    expect(expected.serviceTtftS).not.toBeNull();
    expect(theory.serviceTtftS!).toBeLessThanOrEqual(expected.serviceTtftS! + 1e-12);
    expect(theory.tpotS!).toBeLessThanOrEqual(expected.tpotS! + 1e-12);
  });

  it("frontier matches brute-force non-dominance", () => {
    const scene = createUiScene();
    scene.workload = { ...scene.workload, prompt: 512, output: 32, batchPerReplica: 1, arrivalRps: 0 };
    const candidates = scene.devices.flatMap((deviceId) =>
      [1, 2, 4].flatMap((tp) =>
        [1, 2].flatMap((dp) =>
          [1].map((batch) =>
            estimateCandidate({
              scene,
              deviceId,
              parallel: { tp, pp: 1, dp, pcp: 1, dcp: 1, ep: 1 },
              batchPerReplica: batch,
            }),
          ),
        ),
      ),
    );
    const frontier = paretoFrontier(candidates, "P");
    const points = candidates
      .map((candidate) => frontierPoint(candidate, "P"))
      .filter((point): point is NonNullable<typeof point> => point !== null);
    for (const candidate of frontier) {
      const point = frontierPoint(candidate, "P")!;
      for (const other of points) {
        if (other.candidate.id === candidate.id) continue;
        const dominated =
          point.x >= other.x &&
          point.y <= other.y &&
          (point.x > other.x || point.y < other.y);
        expect(dominated, `${candidate.id} dominated by ${other.candidate.id}`).toBe(false);
      }
    }
    expect(frontier.length).toBeGreaterThan(0);
  });
});
