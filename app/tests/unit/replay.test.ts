import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { parseScene } from "../../src/schema/scene";
import { estimateCandidate } from "../../src/core/engine";
import { simulateReplay } from "../../src/replay/simulator";
import type { RequestRecord } from "../../src/schema/types";

function request(
  id: string,
  arrivalMs: number,
  inputTokens: number,
  outputTokens: number,
): RequestRecord {
  return { id, arrivalMs, inputTokens, outputTokens, prefixId: null, line: 1 };
}

describe("event replay", () => {
  const scene = parseScene(smoke);
  const candidate = estimateCandidate({ scene, deviceId: "toy-chip-v1" });

  it("replays one request without fabricating intervals", () => {
    const result = simulateReplay(
      { mode: "mixed", mixed: candidate },
      [request("r1", 0, 128, 3)],
      scene,
      { maxEvents: 5000 },
    );
    expect(result.completed).toBe(1);
    expect(result.ttft.count).toBe(1);
    expect(result.itl.count).toBe(2);
    expect(result.e2e.count).toBe(1);
    expect(result.outputTps).toBeGreaterThan(0);
  });

  it("returns null ITL for output=1", () => {
    const result = simulateReplay(
      { mode: "mixed", mixed: candidate },
      [request("r1", 0, 128, 1)],
      scene,
      { maxEvents: 5000 },
    );
    expect(result.completed).toBe(1);
    expect(result.itl.count).toBe(0);
    expect(result.e2e.p99).not.toBeNull();
  });

  it("handles simultaneous arrivals and queueing", () => {
    const result = simulateReplay(
      { mode: "mixed", mixed: candidate },
      [request("a", 0, 64, 2), request("b", 0, 64, 2), request("c", 0, 64, 2)],
      scene,
      { maxEvents: 20000 },
    );
    expect(result.requests).toBe(3);
    expect(result.admitted).toBeGreaterThan(0);
    expect(result.completed + result.unfinished + result.timedOut + result.rejected).toBe(3);
    expect(result.peakQueue).toBeGreaterThanOrEqual(0);
  });

  it("rejects a request whose KV alone does not fit", () => {
    const constrained = {
      ...candidate,
      peakBreakdown: candidate.peakBreakdown
        ? { ...candidate.peakBreakdown, weightsBytes: 16 * 2 ** 30 - 1024 }
        : null,
    };
    const result = simulateReplay(
      { mode: "mixed", mixed: constrained },
      [request("huge", 0, 1048576, 1048576)],
      scene,
      { maxEvents: 5000 },
    );
    expect(result.rejected).toBe(1);
    expect(result.memoryFeasible).toBe(0);
    expect(result.completed).toBe(0);
  });

  it("replays split P/D with a transfer", () => {
    const result = simulateReplay(
      { mode: "split", p: candidate, d: candidate },
      [request("r1", 0, 128, 3)],
      scene,
      { maxEvents: 5000 },
    );
    expect(result.completed).toBe(1);
    expect(result.ttft.count).toBe(1);
    expect(result.itl.count).toBe(2);
  });
});
