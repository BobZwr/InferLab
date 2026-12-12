import { describe, expect, it } from "vitest";
import smoke from "../fixtures/smoke.json";
import { parseScene, SceneValidationError, migrateScene } from "../../src/schema/scene";
import { canonicalJson } from "../../src/schema/hash";
import { importModelConfig } from "../../src/catalog/custom";
import { precisionMatrix, MATRIX_OPERATORS, PRECISIONS } from "../../src/compare/matrix";
import { getDevice } from "../../src/catalog";
import { compareMeasured, parseBenchmarkText } from "../../src/compare/measured";
import { parseRequests } from "../../src/replay/parser";

describe("scene validation", () => {
  it("parses the smoke fixture", () => {
    const scene = parseScene(smoke);
    expect(scene.workload.prompt).toBe(128);
    expect(scene.runtime.firstToken).toBe("P");
  });

  it("rejects DCP divisibility with a path", () => {
    try {
      parseScene({ ...smoke, parallel: { ...smoke.parallel, dcp: 3 } });
      throw new Error("should fail");
    } catch (error) {
      expect(error).toBeInstanceOf(SceneValidationError);
      expect((error as SceneValidationError).reasons[0].path).toBe("parallel.dcp");
    }
  });

  it("rejects prefix greater than prompt", () => {
    try {
      parseScene({ ...smoke, runtime: { ...smoke.runtime, prefixTokens: 256 } });
      throw new Error("should fail");
    } catch (error) {
      expect((error as SceneValidationError).reasons[0].code).toBe("E_PREFIX_EXCEEDS_PROMPT");
    }
  });

  it("migrates the dev-manual shape", () => {
    const migrated = migrateScene({
      schemaVersion: 0,
      modelId: "toy-dense-v1",
      deviceId: "toy-chip-v1",
      mode: "theory",
      precision: smoke.precision,
      parallel: smoke.parallel,
      load: { prompt: 128, output: 16, batch: 2, arrivalRps: 1 },
      runtime: { block: 16, chunk: 64 },
      slo: { ttftP99Ms: 2000, itlP99Ms: 60, e2eP99Ms: null },
      seed: 42,
    });
    expect(migrated.devices).toEqual(["toy-chip-v1"]);
    expect(migrated.workload.batchPerReplica).toBe(2);
    expect(migrated.runtime.blockTokens).toBe(16);
  });

  it("rejects non-finite JSON hashes", () => {
    expect(() => canonicalJson({ value: Number.NaN })).toThrow();
  });
});

describe("catalog and matrix", () => {
  it("has 67 operators and 469 cells", () => {
    expect(MATRIX_OPERATORS).toHaveLength(67);
    const rows = precisionMatrix(getDevice("toy-chip-v4")!);
    expect(rows).toHaveLength(67);
    expect(rows.flatMap((row) => row.cells)).toHaveLength(67 * PRECISIONS.length);
    expect(rows.flatMap((row) => row.cells)).toHaveLength(469);
  });

  it("imports a HuggingFace-like config", () => {
    const result = importModelConfig({
      text_config: {
        model_type: "demo",
        num_hidden_layers: 3,
        hidden_size: 512,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 64,
        intermediate_size: 1024,
        vocab_size: 4096,
        n_routed_experts: 8,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
      },
    });
    expect(result.model.numLayers).toBe(3);
    expect(result.model.attention).toBe("GQA");
    expect(result.model.layerTypes).toEqual(["dense", "moe", "moe"]);
    expect(result.model.experts).toBe(8);
  });

  it("parses measured JSON and rejects deviceUs≤0", () => {
    const parsed = parseBenchmarkText(
      JSON.stringify([
        { opId: "gemm", deviceUs: 10, eagerUs: 12, shape: "M=1" },
        { opId: "bad", deviceUs: 0 },
      ]),
    );
    expect(parsed.rows).toHaveLength(1);
    expect(parsed.issues).toHaveLength(1);
    const comparison = compareMeasured(parsed.rows[0], 8, 7);
    expect(comparison.errorRatio).toBeCloseTo(-0.2);
    expect(comparison.attainment).toBeCloseTo(0.7);
    expect(comparison.audit).toBe(false);
  });

  it("parses CSV and isolates bad rows", () => {
    const parsed = parseRequests(
      "id,arrivalMs,inputTokens,outputTokens\nr1,0,128,16\nbad,-1,0,0\nr2,5,64,8",
    );
    expect(parsed.requests.map((request) => request.id)).toEqual(["r1", "r2"]);
    expect(parsed.issues).toHaveLength(1);
    expect(parsed.requests[0].line).toBe(2);
  });
});
