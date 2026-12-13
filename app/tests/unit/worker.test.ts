import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { parseScene } from "../../src/schema/scene";
import { executeJob } from "../../src/workers/runJob";
import { createUiScene } from "../../src/catalog";
import type { ReplyMsg } from "../../src/workers/messages";

describe("worker jobs", () => {
  it("streams sensitivity rows before the final done reply", async () => {
    const replies: ReplyMsg[] = [];
    await executeJob(
      {
        type: "run",
        runId: "test-sensitivity",
        job: "sensitivity",
        scene: parseScene(smoke),
        options: {
          sensitivity: {
            kind: "batch",
            deviceId: "toy-chip-v1",
            batches: [1, 2, 4],
          },
        },
      },
      (reply) => replies.push(reply),
      () => false,
    );
    const partials = replies.filter((reply) => reply.type === "partial");
    expect(partials).toHaveLength(3);
    expect(partials.every((reply) => reply.sensitivity?.length === 1)).toBe(true);
    const done = replies.find((reply) => reply.type === "done");
    expect(done?.sensitivity).toHaveLength(3);
  });

  it("streams scan candidates before the final done reply", async () => {
    const replies: ReplyMsg[] = [];
    await executeJob(
      {
        type: "run",
        runId: "test-scan",
        job: "scan",
        scene: createUiScene(),
        options: { maxCandidates: 12 },
      },
      (reply) => replies.push(reply),
      () => false,
    );
    const partials = replies.filter((reply) => reply.type === "partial");
    expect(partials.length).toBeGreaterThan(1);
    expect(partials.flatMap((reply) => reply.rows)).toHaveLength(12);
    const done = replies.find((reply) => reply.type === "done");
    expect(done?.candidates).toHaveLength(12);
    expect(done?.coverage?.attempted).toBe(12);
  });
});
