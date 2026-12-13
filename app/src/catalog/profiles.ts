import type { EfficiencyProfile } from "../schema/types";

export const EFFICIENCIES: Record<string, EfficiencyProfile> = {
  "theory-v1": {
    id: "theory-v1",
    label: "理论上界",
    compute: 1,
    vector: 1,
    hbm: 1,
    l2: 1,
    network: 1,
    host: 1,
    assumed: false,
    source: "物理上界：仅保留 ISA、协议、排布与固定开销",
  },
  "assumed-v1": {
    id: "assumed-v1",
    label: "假设预期",
    compute: 0.7,
    vector: 0.7,
    hbm: 0.7,
    l2: 0.8,
    network: 0.85,
    host: 0.8,
    assumed: true,
    source: "未校准的演示效率档；不得用于采购或部署决策",
  },
  "conservative-v1": {
    id: "conservative-v1",
    label: "保守假设",
    compute: 0.55,
    vector: 0.6,
    hbm: 0.6,
    l2: 0.7,
    network: 0.75,
    host: 0.7,
    assumed: true,
    source: "合成保守档；用于压力测试与上界估计",
  },
  "balanced-v1": {
    id: "balanced-v1",
    label: "均衡假设",
    compute: 0.75,
    vector: 0.75,
    hbm: 0.75,
    l2: 0.85,
    network: 0.9,
    host: 0.85,
    assumed: true,
    source: "合成均衡档；用于默认对照",
  },
  "aggressive-v1": {
    id: "aggressive-v1",
    label: "激进假设",
    compute: 0.9,
    vector: 0.9,
    hbm: 0.9,
    l2: 0.95,
    network: 0.95,
    host: 0.9,
    assumed: true,
    source: "合成激进档；仅用于敏感性上界，不是实测",
  },
};

const STORAGE_KEY = "llm-infer-estimator.efficiencies.v1";
const BUILTIN = new Set([
  "theory-v1",
  "assumed-v1",
  "conservative-v1",
  "balanced-v1",
  "aggressive-v1",
]);

export function isBuiltinEfficiency(id: string): boolean {
  return BUILTIN.has(id);
}

export function removeCustomEfficiency(id: string): boolean {
  if (BUILTIN.has(id) || !EFFICIENCIES[id]) return false;
  delete EFFICIENCIES[id];
  saveCustomEfficiencies();
  return true;
}

export function registerEfficiency(profile: EfficiencyProfile): void {
  if (isBuiltinEfficiency(profile.id)) {
    throw new Error(`不能覆盖内置效率档 ${profile.id}`);
  }
  EFFICIENCIES[profile.id] = profile;
  saveCustomEfficiencies();
}

function validEfficiencyNumbers(profile: Partial<EfficiencyProfile>): boolean {
  return (["compute", "vector", "hbm", "l2", "network", "host"] as const).every((key) => {
    const value = profile[key];
    return typeof value === "number" && Number.isFinite(value) && value > 0 && value <= 1;
  });
}

export function loadCustomEfficiencies(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (typeof item !== "object" || item === null) continue;
      const profile = item as Partial<EfficiencyProfile>;
      if (
        typeof profile.id !== "string" ||
        isBuiltinEfficiency(profile.id) ||
        !validEfficiencyNumbers(profile)
      ) {
        continue;
      }
      EFFICIENCIES[profile.id] = {
        ...(profile as EfficiencyProfile),
        label: typeof profile.label === "string" ? profile.label : profile.id,
        assumed: Boolean(profile.assumed),
        source: typeof profile.source === "string" ? profile.source : "本地存储效率档",
      };
    }
  } catch {
    // Ignore corrupt local storage.
  }
}

function saveCustomEfficiencies(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const custom = Object.values(EFFICIENCIES).filter((profile) => !BUILTIN.has(profile.id));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(custom));
  } catch {
    // Storage unavailable; the profile stays in memory.
  }
}

export function getEfficiency(id: string | null): EfficiencyProfile {
  if (id && EFFICIENCIES[id]) return EFFICIENCIES[id];
  return EFFICIENCIES["assumed-v1"];
}
