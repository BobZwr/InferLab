import type {
  DeviceSpec,
  EfficiencyProfile,
  ModelSpec,
  TopologySpec,
} from "../schema/types";
import { MODELS } from "./models";
import { DEVICES } from "./devices";
import { TOPOLOGIES } from "./topologies";
import { EFFICIENCIES, isBuiltinEfficiency, registerEfficiency } from "./profiles";
import { registerCustomModel } from "./custom";
import { importHardware } from "./customHardware";

export interface AssetBundle {
  bundleVersion: 1;
  exportedAt: string;
  models: ModelSpec[];
  devices: DeviceSpec[];
  topologies: TopologySpec[];
  efficiencies: EfficiencyProfile[];
}

export interface AssetImportResult {
  models: number;
  devices: number;
  topologies: number;
  efficiencies: number;
  warnings: string[];
}

export function exportAssetBundle(): AssetBundle {
  return {
    bundleVersion: 1,
    exportedAt: new Date().toISOString(),
    models: Object.values(MODELS).filter((model) => model.id.startsWith("custom-")),
    devices: Object.values(DEVICES).filter((device) => device.id.startsWith("custom-device-")),
    topologies: Object.values(TOPOLOGIES).filter((topology) =>
      topology.id.startsWith("custom-topology-"),
    ),
    efficiencies: Object.values(EFFICIENCIES).filter(
      (profile) => !isBuiltinEfficiency(profile.id),
    ),
  };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function importModel(raw: unknown): ModelSpec {
  if (!isObject(raw)) throw new Error("模型条目不是对象");
  const model = raw as unknown as ModelSpec;
  if (typeof model.id !== "string" || !model.id.startsWith("custom-")) {
    throw new Error("资产包只接受 custom-* 模型");
  }
  if (
    typeof model.numLayers !== "number" ||
    typeof model.hidden !== "number" ||
    !Array.isArray(model.layerTypes)
  ) {
    throw new Error(`模型 ${model.id} 缺少核心字段`);
  }
  return model;
}

function importEfficiency(raw: unknown): EfficiencyProfile {
  if (!isObject(raw)) throw new Error("效率档条目不是对象");
  const profile = raw as unknown as EfficiencyProfile;
  if (typeof profile.id !== "string" || isBuiltinEfficiency(profile.id)) {
    throw new Error("资产包只接受非内置效率档");
  }
  for (const key of ["compute", "vector", "hbm", "l2", "network", "host"] as const) {
    const value = profile[key];
    if (typeof value !== "number" || !Number.isFinite(value) || value <= 0 || value > 1) {
      throw new Error(`效率档 ${profile.id} 的 ${key} 必须在 (0,1]`);
    }
  }
  return profile;
}

export function importAssetBundle(raw: unknown): AssetImportResult {
  if (!isObject(raw)) throw new Error("资产包必须是 JSON 对象");
  if (raw.bundleVersion !== 1) throw new Error("资产包版本必须为 1");
  const warnings: string[] = [];
  let models = 0;
  let devices = 0;
  let topologies = 0;
  let efficiencies = 0;
  if (Array.isArray(raw.models)) {
    for (const item of raw.models) {
      try {
        registerCustomModel(importModel(item));
        models++;
      } catch (error) {
        warnings.push(`模型导入失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
  }
  if (Array.isArray(raw.devices) || Array.isArray(raw.topologies)) {
    try {
      const hardware = importHardware({
        devices: Array.isArray(raw.devices) ? raw.devices : [],
        topologies: Array.isArray(raw.topologies) ? raw.topologies : [],
      });
      devices = hardware.devices.length;
      topologies = hardware.topologies.length;
      warnings.push(...hardware.warnings);
    } catch (error) {
      warnings.push(`硬件导入失败：${error instanceof Error ? error.message : String(error)}`);
    }
  }
  if (Array.isArray(raw.efficiencies)) {
    for (const item of raw.efficiencies) {
      try {
        registerEfficiency(importEfficiency(item));
        efficiencies++;
      } catch (error) {
        warnings.push(`效率档导入失败：${error instanceof Error ? error.message : String(error)}`);
      }
    }
  }
  return { models, devices, topologies, efficiencies, warnings };
}
