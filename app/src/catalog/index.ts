import { type Reason, type Scene, reason } from "../schema/types";
import { createDefaultScene } from "../schema/scene";
import { DEVICES, getDevice, listDevices } from "./devices";
import { MODELS, getModel, listModels } from "./models";
export { PENDING_MODELS } from "./models";
import { TOPOLOGIES, getTopology, listTopologies } from "./topologies";
import { EFFICIENCIES, getEfficiency } from "./profiles";
import { BF16_PRECISION, precisionOptionsFor } from "./precisions";
export { SCENARIO_PRESETS, buildPreset } from "./presets";
export { precisionOptionsFor, declaredPrecisionFor } from "./precisions";

export { DEVICES, MODELS, TOPOLOGIES, EFFICIENCIES };
export { getDevice, getModel, getTopology, getEfficiency, listDevices, listModels, listTopologies };

const DEFAULT_PRECISION =
  precisionOptionsFor(MODELS["deepseek-v4.1-flash"])[0]?.precision ?? BF16_PRECISION;

export function createSmokeScene(): Scene {
  return createDefaultScene();
}

export function createRealScene(): Scene {
  return {
    schemaVersion: 1,
    modelId: "deepseek-v4.1-flash",
    devices: ["nvidia-h100-sxm-80gb", "nvidia-h200-sxm-141gb", "nvidia-b200-sxm-192gb"],
    topologyId: "nvidia-cluster-1024",
    mode: "expected",
    efficiencyId: "assumed-v1",
    precision: { ...DEFAULT_PRECISION },
    parallel: { tp: 8, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 32 },
    workload: { prompt: 2048, output: 256, batchPerReplica: 1, arrivalRps: 0.1 },
    runtime: {
      blockTokens: 16,
      prefixTokens: 0,
      chunkTokens: 512,
      firstToken: "P",
      offloadTokens: 0,
      continuous: true,
      draftSteps: 0,
      draftAcceptance: 0,
    },
    slo: { ttftP99Ms: 10_000, itlP99Ms: 80, e2eP99Ms: null },
    pd: {
      mode: "split",
      budget: 1024,
      initialP: 512,
      pDeviceId: "nvidia-h200-sxm-141gb",
      dDeviceId: "nvidia-b200-sxm-192gb",
      linkGBs: 50,
      setupUs: 10,
    },
    seed: 42,
  };
}

export function createUiScene(): Scene {
  return {
    schemaVersion: 1,
    modelId: "toy-moe-v1",
    devices: ["toy-chip-v1", "toy-chip-v2", "toy-chip-v3"],
    topologyId: "demo-cluster-v1",
    mode: "expected",
    efficiencyId: "assumed-v1",
    precision: { w: "BF16", a: "BF16", q: "BF16", kv: "BF16", linear: "BF16", expert: "BF16" },
    parallel: { tp: 2, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 2 },
    workload: { prompt: 2048, output: 128, batchPerReplica: 4, arrivalRps: 2 },
    runtime: {
      blockTokens: 16,
      prefixTokens: 0,
      chunkTokens: 512,
      firstToken: "P",
      offloadTokens: 0,
      continuous: true,
      draftSteps: 0,
      draftAcceptance: 0,
    },
    slo: { ttftP99Ms: 5000, itlP99Ms: 60, e2eP99Ms: null },
    pd: {
      mode: "split",
      budget: 1024,
      initialP: 512,
      pDeviceId: "toy-chip-v2",
      dDeviceId: "toy-chip-v1",
      linkGBs: 100,
      setupUs: 10,
    },
    seed: 42,
  };
}

export interface CatalogAsset {
  kind: "model" | "device" | "topology" | "efficiency";
  id: string;
  name: string;
  verified: boolean;
  support: string;
  source: string;
  notes: string[];
}

export function validateSceneCatalog(scene: Scene): Reason[] {
  const reasons: Reason[] = [];
  const model = getModel(scene.modelId);
  if (!model) {
    reasons.push(reason("E_MODEL_NOT_FOUND", "modelId", `模型 ${scene.modelId} 不在目录中`));
  }
  const topology = getTopology(scene.topologyId);
  if (!topology) {
    reasons.push(reason("E_TOPOLOGY_NOT_FOUND", "topologyId", `拓扑 ${scene.topologyId} 不在目录中`));
  }
  for (const id of scene.devices) {
    if (!getDevice(id)) {
      reasons.push(reason("E_DEVICE_NOT_FOUND", "devices", `设备 ${id} 不在目录中`));
    }
  }
  if (!scene.devices.includes(scene.pd.pDeviceId)) {
    reasons.push(
      reason("E_PD_DEVICE_NOT_SELECTED", "pd.pDeviceId", `P 设备 ${scene.pd.pDeviceId} 未包含在 devices 中`),
    );
  }
  if (!scene.devices.includes(scene.pd.dDeviceId)) {
    reasons.push(
      reason("E_PD_DEVICE_NOT_SELECTED", "pd.dDeviceId", `D 设备 ${scene.pd.dDeviceId} 未包含在 devices 中`),
    );
  }
  if (model?.maxContext) {
    const requested =
      scene.runtime.prefixTokens + scene.workload.prompt + scene.workload.output;
    if (requested > model.maxContext) {
      reasons.push(
        reason(
          "E_CONTEXT_EXCEEDS_MODEL",
          "workload",
          `prefix+prompt+output=${requested} 超过模型上下文 ${model.maxContext}`,
        ),
      );
    }
  }
  if (model?.precisionOptions?.length) {
    const declared = model.precisionOptions.some(
      (option) => JSON.stringify(option.precision) === JSON.stringify(scene.precision),
    );
    if (!declared) {
      reasons.push(
        reason(
          "E_PRECISION_NOT_DECLARED",
          "precision",
          `${model.id} 的 config 未声明该精度组合；请从模型精度方案中选择`,
        ),
      );
    }
  }
  return reasons;
}

export function catalogAssets(): CatalogAsset[] {
  return [
    ...listModels().map((m) => ({
      kind: "model" as const,
      id: m.id,
      name: m.name,
      verified: m.verified,
      support: m.support,
      source: m.source,
      notes: m.notes,
    })),
    ...listDevices().map((d) => ({
      kind: "device" as const,
      id: d.id,
      name: d.name,
      verified: d.verified,
      support: d.support,
      source: d.source,
      notes: [`${d.memoryLabel ?? `${(d.memoryBytes / 2 ** 30).toFixed(0)} GiB`} · ${(d.denseFlops / 1e12).toFixed(0)} TFLOP/s · ${(d.hbmBw / 1e9).toFixed(0)} GB/s`],
    })),
    ...listTopologies().map((t) => ({
      kind: "topology" as const,
      id: t.id,
      name: t.name,
      verified: t.verified,
      support: t.support ?? (t.interBw ? "可跨域" : "仅域内"),
      source: t.source,
      notes: [`${t.cards} 卡 · ${t.cardsPerDomain} 卡/域`],
    })),
    ...Object.values(EFFICIENCIES).map((e) => ({
      kind: "efficiency" as const,
      id: e.id,
      name: e.label,
      verified: !e.assumed,
      support: e.assumed ? "假设" : "物理上界",
      source: e.source,
      notes: [`compute ${e.compute} · hbm ${e.hbm} · l2 ${e.l2} · network ${e.network}`],
    })),
  ];
}
