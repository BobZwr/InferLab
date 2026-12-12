import type { Scene } from "../schema/types";

export interface ScenarioPreset {
  id: "deepseek-v4.1-flash-native" | "deepseek-v4.1-flash-w8a8";
  name: string;
  description: string;
}

export const SCENARIO_PRESETS: ScenarioPreset[] = [
  {
    id: "deepseek-v4.1-flash-native",
    name: "DeepSeek-V4.1-Flash · 原生 BF16",
    description: "40 层 MoE，TP8/DP4/EP32，32 卡；容量基线 arrival=0；V4.1 压缩注意力/Engram/hc 未实现，按 MLA-like 代理。",
  },
  {
    id: "deepseek-v4.1-flash-w8a8",
    name: "DeepSeek-V4.1-Flash · W8A8",
    description: "同一模型与并行布局，权重/激活 INT8；V4.1 高级路径仍为代理。",
  },
];

export function buildPreset(id: ScenarioPreset["id"], base: Scene): Scene {
  const native = id === "deepseek-v4.1-flash-native";
  const w = native ? "BF16" : "INT8";
  const a = native ? "BF16" : "INT8";
  return {
    ...base,
    modelId: "deepseek-v4.1-flash",
    devices: ["nvidia-h100-sxm-80gb", "nvidia-h200-sxm-141gb", "nvidia-b200-sxm-192gb"],
    topologyId: "nvidia-cluster-1024",
    mode: "expected",
    efficiencyId: "assumed-v1",
    precision: { w, a, q: "BF16", kv: "BF16", linear: "BF16" },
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
