import type { Scene } from "../schema/types";
import { MODELS } from "./models";
import { precisionOptionsFor } from "./precisions";

export type ScenarioPresetId =
  | "deepseek-v4.1-flash-w8a8"
  | "deepseek-v4.1-flash-official";

export interface ScenarioPreset {
  id: ScenarioPresetId;
  name: string;
  description: string;
}

const DEEPSEEK_OPTIONS = precisionOptionsFor(MODELS["deepseek-v4.1-flash"]);
const OFFICIAL =
  DEEPSEEK_OPTIONS.find((option) => option.id === "official-fp8-fp4") ?? DEEPSEEK_OPTIONS[0];
const W8A8 =
  DEEPSEEK_OPTIONS.find((option) => option.id === "w8a8-int8") ?? OFFICIAL;

export const SCENARIO_PRESETS: ScenarioPreset[] = [
  {
    id: "deepseek-v4.1-flash-w8a8",
    name: "DeepSeek-V4.1-Flash · W8A8 · Atlas A3 · TP4/DP4",
    description:
      "默认场景：官方架构 + W8A8（INT8）部署口径，8×910C / 16 die（每 die 64GB），Atlas 900 A3，TP4/DP4/EP16，总 batch 256（DP4 × 64/副本）。16 个逻辑 die 刚好覆盖一个 A3 节点；PD 预算 32 die 需要 2 个节点。",
  },
  {
    id: "deepseek-v4.1-flash-official",
    name: "DeepSeek-V4.1-Flash · 官方原生 FP8/FP4",
    description:
      "config.json：FP8 block W8A8 + dynamic activation、routed experts FP4、KV cache FP4；TP8/DP4/EP32，32 卡。H100/H200 会把 FP4 回退到 FP8。",
  },
];

export function buildPreset(id: ScenarioPresetId, base: Scene): Scene {
  if (id === "deepseek-v4.1-flash-w8a8") {
    return {
      ...base,
      modelId: "deepseek-v4.1-flash",
      devices: ["huawei-ascend-910c-die-64gb"],
      topologyId: "huawei-atlas-900-a3",
      mode: "expected",
      efficiencyId: "assumed-v1",
      precision: { ...(W8A8?.precision ?? base.precision) },
      parallel: { tp: 4, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 16 },
      workload: { prompt: 2048, output: 256, batchPerReplica: 64, arrivalRps: 0.1 },
      runtime: {
        ...base.runtime,
        blockTokens: 16,
        prefixTokens: 0,
        chunkTokens: 512,
        firstToken: "P",
        offloadTokens: 0,
        continuous: true,
        draftSteps: 0,
        draftAcceptance: 0,
        includeMtp: true,
        sparseKvInt8: false,
      },
      slo: { ttftP99Ms: 10_000, itlP99Ms: 80, e2eP99Ms: null },
      pd: {
        ...base.pd,
        mode: "split",
        budget: 32,
        initialP: 16,
        pDeviceId: "huawei-ascend-910c-die-64gb",
        dDeviceId: "huawei-ascend-910c-die-64gb",
        linkGBs: 25,
        setupUs: 10,
      },
    };
  }
  return {
    ...base,
    modelId: "deepseek-v4.1-flash",
    devices: ["nvidia-h100-sxm-80gb", "nvidia-h200-sxm-141gb", "nvidia-b200-sxm-192gb"],
    topologyId: "nvidia-cluster-1024",
    mode: "expected",
    efficiencyId: "assumed-v1",
    precision: { ...(OFFICIAL?.precision ?? base.precision) },
    parallel: { tp: 8, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 32 },
    workload: { prompt: 4096, output: 512, batchPerReplica: 1, arrivalRps: 0 },
    runtime: {
      ...base.runtime,
      blockTokens: 16,
      prefixTokens: 0,
      chunkTokens: 512,
      firstToken: "P",
      offloadTokens: 0,
      continuous: true,
      draftSteps: 0,
      draftAcceptance: 0,
      includeMtp: true,
      sparseKvInt8: false,
    },
    slo: { ttftP99Ms: 10_000, itlP99Ms: 80, e2eP99Ms: null },
    pd: {
      ...base.pd,
      mode: "split",
      budget: 1024,
      initialP: 512,
      pDeviceId: "nvidia-h200-sxm-141gb",
      dDeviceId: "nvidia-b200-sxm-192gb",
      linkGBs: 50,
      setupUs: 10,
    },
  };
}
