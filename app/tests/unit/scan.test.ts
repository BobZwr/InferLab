import { describe, expect, it } from "vitest";
import { createUiScene } from "../../src/catalog";
import { scanScene } from "../../src/core/engine";

describe("scan", () => {
  it("scans a small UI grid", () => {
    const scene = createUiScene();
    const started = Date.now();
    const result = scanScene(scene, { maxCandidates: 12 });
    console.log("scan ms", Date.now() - started, "candidates", result.candidates.length, "rejected", result.rejected);
    expect(result.candidates.length).toBeGreaterThan(0);
  });
});
