import type { Scene } from "../schema/types";
import { MODELS } from "./models";
import { precisionOptionsFor } from "./precisions";

export interface ScenarioPreset {
  id: "deepseek-v4.1-flash-official";
  name: string;
  description: string;
}

const DEEPSEEK_OPTIONS = precisionOptionsFor(MODELS["deepseek-v4.1-flash"]);
const OFFICIAL =
  DEEPSEEK_OPTIONS.find((option) => option.id === "official-fp8-fp4") ?? DEEPSEEK_OPTIONS[0];

export const SCENARIO_PRESETS: ScenarioPreset[] = [
  {
    id: "deepseek-v4.1-flash-official",
    name: "DeepSeek-V4.1-Flash · 官方原生 FP8/FP4",
    description:
      "config.json：FP8 block W8A8 + dynamic activation、routed experts FP4、KV cache FP4；TP8/DP4/EP32，32 卡。H100/H200 会把 FP4 回退到 FP8。",
  },
];

export function buildPreset(id: ScenarioPreset["id"], base: Scene): Scene {
  void id;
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
