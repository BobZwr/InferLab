import { z } from "zod";
import type { Reason, Scene } from "./types";
import { reason } from "./types";

const dtypeSchema = z.enum(["BF16", "FP16", "FP8", "MXFP8", "MXFP4", "FP4", "W4A8", "W4A4", "INT8"]);
const positiveInt = z.number().int().positive().finite();
const nonNegativeInt = z.number().int().nonnegative().finite();

const precisionSchema = z.object({
  w: dtypeSchema,
  a: dtypeSchema,
  q: dtypeSchema,
  kv: dtypeSchema,
  linear: dtypeSchema,
  expert: dtypeSchema,
});

const parallelSchema = z.object({
  tp: positiveInt,
  pp: positiveInt,
  dp: positiveInt,
  pcp: positiveInt,
  dcp: positiveInt,
  ep: positiveInt,
});

const workloadSchema = z.object({
  prompt: positiveInt,
  output: positiveInt,
  batchPerReplica: positiveInt,
  arrivalRps: z.number().nonnegative().finite(),
});

const runtimeSchema = z.object({
  blockTokens: positiveInt,
  prefixTokens: nonNegativeInt,
  chunkTokens: positiveInt,
  firstToken: z.enum(["P", "D"]),
  offloadTokens: nonNegativeInt.default(0),
  continuous: z.boolean().default(true),
  draftSteps: nonNegativeInt.default(0),
  draftAcceptance: z.number().min(0).max(1).default(0),
  includeMtp: z.boolean().default(true),
  sparseKvInt8: z.boolean().default(false),
});

const sloSchema = z.object({
  ttftP99Ms: z.number().positive().finite().nullable(),
  itlP99Ms: z.number().positive().finite().nullable(),
  e2eP99Ms: z.number().positive().finite().nullable(),
});

const pdSchema = z.object({
  mode: z.enum(["mixed", "split"]),
  budget: positiveInt,
  initialP: positiveInt,
  pDeviceId: z.string().min(1),
  dDeviceId: z.string().min(1),
  linkGBs: z.number().positive().finite(),
  setupUs: z.number().nonnegative().finite(),
});

export const sceneSchema = z
  .object({
    schemaVersion: z.literal(1),
    modelId: z.string().min(1),
    devices: z.array(z.string().min(1)).min(1).max(12),
    topologyId: z.string().min(1),
    mode: z.enum(["theory", "expected"]),
    efficiencyId: z.string().min(1).nullable(),
    precision: precisionSchema,
    parallel: parallelSchema,
    workload: workloadSchema,
    runtime: runtimeSchema,
    slo: sloSchema,
    pd: pdSchema,
    seed: z.number().int().finite(),
  })
  .superRefine((scene, ctx) => {
    if (scene.runtime.prefixTokens > scene.workload.prompt) {
      ctx.addIssue({
        code: "custom",
        path: ["runtime", "prefixTokens"],
        message: `prefixTokens ${scene.runtime.prefixTokens} 不能大于 prompt ${scene.workload.prompt}`,
      });
    }
    if ((scene.parallel.tp * scene.parallel.dp) % scene.parallel.ep !== 0) {
      ctx.addIssue({
        code: "custom",
        path: ["parallel", "ep"],
        message: `(TP×DP)=${scene.parallel.tp * scene.parallel.dp} 无法整除 EP=${scene.parallel.ep}`,
      });
    }
    if (scene.parallel.tp % scene.parallel.dcp !== 0) {
      ctx.addIssue({
        code: "custom",
        path: ["parallel", "dcp"],
        message: `TP=${scene.parallel.tp} 无法整除 DCP=${scene.parallel.dcp}`,
      });
    }
    if (scene.pd.mode === "split" && scene.pd.budget < 2) {
      ctx.addIssue({
        code: "custom",
        path: ["pd", "budget"],
        message: "分离部署预算至少为 2 卡",
      });
    }
  });

export type SceneParsed = z.infer<typeof sceneSchema>;

export class SceneValidationError extends Error {
  reasons: Reason[];

  constructor(reasons: Reason[]) {
    super(reasons.map((r) => `${r.code} ${r.path}: ${r.detail}`).join("; "));
    this.name = "SceneValidationError";
    this.reasons = reasons;
  }
}

const defaultScene = (): Scene => ({
  schemaVersion: 1,
  modelId: "toy-dense-v1",
  devices: ["toy-chip-v1"],
  topologyId: "toy-topology-v1",
  mode: "theory",
  efficiencyId: null,
  precision: { w: "BF16", a: "BF16", q: "BF16", kv: "BF16", linear: "BF16", expert: "BF16" },
  parallel: { tp: 2, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
  workload: { prompt: 128, output: 16, batchPerReplica: 2, arrivalRps: 1 },
  runtime: {
    blockTokens: 16,
    prefixTokens: 0,
    chunkTokens: 64,
    firstToken: "P",
    offloadTokens: 0,
    continuous: true,
    draftSteps: 0,
    draftAcceptance: 0,
    includeMtp: true,
    sparseKvInt8: false,
  },
  slo: { ttftP99Ms: 2000, itlP99Ms: 60, e2eP99Ms: null },
  pd: {
    mode: "split",
    budget: 1024,
    initialP: 512,
    pDeviceId: "toy-chip-v1",
    dDeviceId: "toy-chip-v1",
    linkGBs: 100,
    setupUs: 10,
  },
  seed: 42,
});

export function createDefaultScene(): Scene {
  return defaultScene();
}

function num(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function str(value: unknown, fallback: string): string {
  return typeof value === "string" && value.length > 0 ? value : fallback;
}

function nullableThreshold(value: unknown, fallback: number | null): number | null {
  if (value === null || value === undefined) return fallback;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

/**
 * Accepts the v1 contract and the two earlier drafts:
 * - legacy shape: devices[], load{batch}, runtime{chunk,block,prefixHit,offload}
 * - migration shape: deviceId, workload{batchPerReplica}, runtime{blockTokens,...}
 * Unknown future schema versions are rejected instead of guessed.
 */
export function migrateScene(raw: unknown): Scene {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new SceneValidationError([reason("E_SCHEMA_INVALID", "root", "场景必须是 JSON 对象")]);
  }
  const source = raw as Record<string, unknown>;
  const version = source.schemaVersion;
  const versionNumber =
    typeof version === "number"
      ? version
      : typeof version === "string" && /^\d+$/.test(version.trim())
        ? Number(version)
        : undefined;
  if (versionNumber !== undefined && versionNumber > 1) {
    throw new SceneValidationError([
      reason("E_SCHEMA_FUTURE", "schemaVersion", `不支持未来版本 ${version}`),
    ]);
  }
  if (versionNumber === 1) {
    const precision = (source.precision ?? {}) as Record<string, unknown>;
    return {
      ...source,
      precision: {
        ...precision,
        expert: precision.expert ?? precision.a ?? "BF16",
      },
    } as unknown as Scene;
  }

  const defaults = defaultScene();
  const runtimeRaw = (source.runtime ?? {}) as Record<string, unknown>;
  const workloadRaw = (source.workload ?? source.load ?? {}) as Record<string, unknown>;
  const pdRaw = (source.pd ?? {}) as Record<string, unknown>;
  const precisionRaw = (source.precision ?? {}) as Record<string, unknown>;
  const parallelRaw = (source.parallel ?? {}) as Record<string, unknown>;
  const sloRaw = (source.slo ?? {}) as Record<string, unknown>;
  const devicesRaw = source.devices;
  const deviceId = typeof source.deviceId === "string" ? source.deviceId : null;
  const devices = Array.isArray(devicesRaw)
    ? devicesRaw.filter((x): x is string => typeof x === "string" && x.length > 0)
    : deviceId
      ? [deviceId]
      : defaults.devices;
  const offload = runtimeRaw.offload;
  const prompt = num(workloadRaw.prompt, defaults.workload.prompt);
  const migrated: Scene = {
    schemaVersion: 1,
    modelId: str(source.modelId, defaults.modelId),
    devices: devices.length ? devices : defaults.devices,
    topologyId: str(source.topologyId, defaults.topologyId),
    mode: source.mode === "expected" ? "expected" : "theory",
    efficiencyId:
      typeof source.efficiencyId === "string"
        ? source.efficiencyId
        : typeof runtimeRaw.efficiencyId === "string"
          ? runtimeRaw.efficiencyId
          : null,
    precision: {
      w: (precisionRaw.w as Scene["precision"]["w"]) ?? defaults.precision.w,
      a: (precisionRaw.a as Scene["precision"]["a"]) ?? defaults.precision.a,
      q: (precisionRaw.q as Scene["precision"]["q"]) ?? defaults.precision.q,
      kv: (precisionRaw.kv as Scene["precision"]["kv"]) ?? defaults.precision.kv,
      linear: (precisionRaw.linear as Scene["precision"]["linear"]) ?? defaults.precision.linear,
      expert:
        (precisionRaw.expert as Scene["precision"]["expert"]) ??
        (precisionRaw.a as Scene["precision"]["expert"]) ??
        defaults.precision.expert,
    },
    parallel: {
      tp: num(parallelRaw.tp, defaults.parallel.tp),
      pp: num(parallelRaw.pp, defaults.parallel.pp),
      dp: num(parallelRaw.dp, defaults.parallel.dp),
      pcp: num(parallelRaw.pcp, defaults.parallel.pcp),
      dcp: num(parallelRaw.dcp, defaults.parallel.dcp),
      ep: num(parallelRaw.ep, defaults.parallel.ep),
    },
    workload: {
      prompt,
      output: num(workloadRaw.output, defaults.workload.output),
      batchPerReplica: num(
        workloadRaw.batchPerReplica ?? workloadRaw.batch,
        defaults.workload.batchPerReplica,
      ),
      arrivalRps: num(workloadRaw.arrivalRps, defaults.workload.arrivalRps),
    },
    runtime: {
      blockTokens: num(runtimeRaw.blockTokens ?? runtimeRaw.block, defaults.runtime.blockTokens),
      prefixTokens: num(
        runtimeRaw.prefixTokens ?? runtimeRaw.prefixHit,
        defaults.runtime.prefixTokens,
      ),
      chunkTokens: num(runtimeRaw.chunkTokens ?? runtimeRaw.chunk, defaults.runtime.chunkTokens),
      firstToken: runtimeRaw.firstToken === "D" ? "D" : "P",
      offloadTokens:
        typeof offload === "number" ? offload : offload === true ? prompt : defaults.runtime.offloadTokens,
      continuous: runtimeRaw.continuous !== false,
      draftSteps: num(runtimeRaw.draftSteps, defaults.runtime.draftSteps),
      draftAcceptance: Math.min(
        1,
        Math.max(0, num(runtimeRaw.draftAcceptance, defaults.runtime.draftAcceptance)),
      ),
      includeMtp: runtimeRaw.includeMtp !== false,
      sparseKvInt8: runtimeRaw.sparseKvInt8 === true,
    },
    slo: {
      ttftP99Ms: nullableThreshold(sloRaw.ttftP99Ms, defaults.slo.ttftP99Ms),
      itlP99Ms: nullableThreshold(sloRaw.itlP99Ms, defaults.slo.itlP99Ms),
      e2eP99Ms: nullableThreshold(sloRaw.e2eP99Ms, defaults.slo.e2eP99Ms),
    },
    pd: {
      mode: pdRaw.mode === "mixed" ? "mixed" : "split",
      budget: num(pdRaw.budget, defaults.pd.budget),
      initialP: num(pdRaw.initialP, defaults.pd.initialP),
      pDeviceId: str(pdRaw.pDeviceId ?? pdRaw.pDevice, devices[0] ?? defaults.pd.pDeviceId),
      dDeviceId: str(pdRaw.dDeviceId ?? pdRaw.dDevice, devices[0] ?? defaults.pd.dDeviceId),
      linkGBs: num(pdRaw.linkGBs, defaults.pd.linkGBs),
      setupUs: num(pdRaw.setupUs, defaults.pd.setupUs),
    },
    seed: num(source.seed, defaults.seed),
  };
  return migrated;
}

export function parseScene(raw: unknown): Scene {
  const migrated = migrateScene(raw);
  const parsed = sceneSchema.safeParse(migrated);
  if (!parsed.success) {
    const reasons = parsed.error.issues.map((issue) => {
      const path = issue.path.length ? issue.path.join(".") : "root";
      const isCrossField = path === "parallel.ep" || path === "parallel.dcp";
      return reason(
        path === "parallel.ep"
          ? "E_EP_DIVISIBILITY"
          : path === "parallel.dcp"
            ? "E_DCP_DIVISIBILITY"
            : path === "runtime.prefixTokens"
              ? "E_PREFIX_EXCEEDS_PROMPT"
              : isCrossField
                ? "E_SCHEMA_INVALID"
                : "E_SCHEMA_INVALID",
        path,
        issue.message,
      );
    });
    throw new SceneValidationError(reasons);
  }
  return parsed.data;
}
