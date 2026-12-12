import { describe, expect, it } from "vitest";
import { createUiScene } from "../../src/catalog";
import { estimateCandidate } from "../../src/core/engine";
import { syntheticRequests } from "../../src/replay/parser";
import { simulateReplay } from "../../src/replay/simulator";

describe("replay scale", () => {
  it("replays 120 synthetic requests", () => {
    const scene = createUiScene();
    const candidate = estimateCandidate({
      scene,
      deviceId: "toy-chip-v2",
      parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      batchPerReplica: 16,
    });
    const requests = syntheticRequests({
      count: 120,
      arrivalRps: 2,
      prompt: scene.workload.prompt,
      output: scene.workload.output,
      seed: 42,
    }).requests;
    const started = Date.now();
    const result = simulateReplay(
      { mode: "mixed", mixed: candidate },
      requests,
      scene,
      { timeoutMs: 120000, chunkTokens: 512, blockTokens: 16, maxEvents: 200000 },
    );
    console.log(
      "replay ms",
      Date.now() - started,
      "requests",
      result.requests,
      "completed",
      result.completed,
      "unfinished",
      result.unfinished,
      "events",
      result.events.length,
      "ttft",
      result.ttft, "peak", result.peakConcurrency, "queue", result.peakQueue,
    );
    expect(result.requests).toBe(120);
    expect(result.completed).toBeGreaterThan(0);
  }, 30000);

  it("admits a batch under load", () => {
    const scene = createUiScene();
    const candidate = estimateCandidate({
      scene,
      deviceId: "toy-chip-v2",
      parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      batchPerReplica: 8,
    });
    const requests = syntheticRequests({
      count: 60,
      arrivalRps: 5000,
      prompt: 256,
      output: 16,
      seed: 7,
    }).requests;
    const result = simulateReplay({ mode: "mixed", mixed: candidate }, requests, scene, { maxEvents: 200000 });
    console.log("loaded peak", result.peakConcurrency, "queue", result.peakQueue, "completed", result.completed);
    expect(result.peakConcurrency).toBeGreaterThan(1);
  }, 30000);
});
