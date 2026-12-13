import type { DeviceSpec, DType, TopologySpec } from "../schema/types";
import { hashObject } from "../schema/hash";
import { DEVICES } from "./devices";
import { TOPOLOGIES } from "./topologies";
import { getEfficiency } from "./profiles";

const DEVICE_KEY = "llm-infer-estimator.custom-devices.v1";
const TOPOLOGY_KEY = "llm-infer-estimator.custom-topologies.v1";

export interface ImportHardwareResult {
  devices: DeviceSpec[];
  topologies: TopologySpec[];
  warnings: string[];
}

const DTYPES: DType[] = ["BF16", "FP16", "FP8", "MXFP8", "MXFP4", "FP4", "W4A8", "W4A4", "INT8"];

function obj(raw: unknown): Record<string, unknown> | null {
  return typeof raw === "object" && raw !== null && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

function num(source: Record<string, unknown>, key: string, fallback: number): number {
  const value = source[key];
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function str(source: Record<string, unknown>, key: string, fallback: string): string {
  const value = source[key];
  return typeof value === "string" && value.trim() ? value.trim() : fallback;
}

function dtypeList(source: Record<string, unknown>, key: string, fallback: DType[]): DType[] {
  const value = source[key];
  if (!Array.isArray(value)) return fallback;
  const result = value.filter((item): item is DType => DTYPES.includes(item as DType));
  return result.length ? result : fallback;
}

function customId(prefix: string, source: Record<string, unknown>): string {
  const raw = str(source, "id", "");
  const base = raw || `${prefix}-${hashObject(source).slice(0, 8)}`;
  return base.startsWith(prefix) ? base : `${prefix}-${base.replace(/[^a-zA-Z0-9._-]/g, "-")}`;
}

export function importDevice(raw: unknown): DeviceSpec {
  const source = obj(raw);
  if (!source) throw new Error("设备定义必须是 JSON 对象");
  const memoryBytes = num(source, "memoryBytes", 0);
  const denseFlops = num(source, "denseFlops", 0);
  const hbmBw = num(source, "hbmBw", 0);
  if (memoryBytes <= 0 || denseFlops <= 0 || hbmBw <= 0) {
    throw new Error("设备需要正数 memoryBytes、denseFlops、hbmBw");
  }
  const id = customId("custom-device", source);
  if (DEVICES[id] && !id.startsWith("custom-device")) {
    throw new Error(`设备 ID ${id} 与内置设备冲突`);
  }
  const supportedRaw = dtypeList(source, "supportedDtypes", ["BF16", "FP16"]);
  const nativeRaw = dtypeList(source, "nativeDtypes", supportedRaw);
  const dtypePeakRaw = obj(source.dtypePeak) ?? {};
  const dtypePeak: Partial<Record<DType, number>> = {};
  for (const dtype of supportedRaw) {
    const explicit = dtypePeakRaw[dtype];
    if (typeof explicit === "number" && Number.isFinite(explicit) && explicit > 0) {
      dtypePeak[dtype] = explicit;
    } else if (dtype === "BF16" || dtype === "FP16") {
      dtypePeak[dtype] = denseFlops;
    }
  }
  // A dtype without a peak would silently fall back to the BF16 rate in
  // peakFor(). Drop it from the executable set instead of pretending.
  const dropped = supportedRaw.filter((dtype) => !dtypePeak[dtype]);
  const supported = supportedRaw.filter((dtype) => dtypePeak[dtype]);
  const native = nativeRaw.filter((dtype) => supported.includes(dtype));
  if (supported.length === 0) {
    throw new Error("设备没有可执行精度：请提供 BF16/FP16，或为声明的精度给出 dtypePeak");
  }
  const tileRaw = obj(source.tile) ?? {};
  const device: DeviceSpec = {
    id,
    name: str(source, "name", id),
    vendor: str(source, "vendor", "Custom"),
    revision: str(source, "revision", "imported"),
    memoryBytes,
    memoryLabel: str(source, "memoryLabel", `${(memoryBytes / 1e9).toFixed(0)} GB`),
    denseFlops,
    vectorFlops: num(source, "vectorFlops", denseFlops * 0.05),
    hbmBw,
    l2Bytes: num(source, "l2Bytes", 64 * 1024 * 1024),
    l2Bw: num(source, "l2Bw", hbmBw * 2),
    units: num(source, "units", 64),
    tile: {
      m: num(tileRaw, "m", 128),
      n: num(tileRaw, "n", 128),
      k: num(tileRaw, "k", 32),
    },
    launchS: num(source, "launchS", 1.5e-6),
    dtypePeak,
    supportedDtypes: supported,
    nativeDtypes: native,
    efficiency: getEfficiency(str(source, "efficiencyProfileId", "assumed-v1")),
    verified: false,
    support: "partial",
    source: str(source, "source", "用户导入设备定义"),
    calibration: {
      status: "estimated",
      verifiedFields: [],
      estimatedFields: ["memoryBytes", "denseFlops", "hbmBw", "dtypePeak"],
      efficiencyProfileId: str(source, "efficiencyProfileId", "assumed-v1"),
      efficiencyStatus: "assumed",
      sourceUrls: typeof source.source === "string" ? [source.source] : [],
      notes: [
        "用户导入；未经实测校准。",
        ...(dropped.length > 0
          ? [`${dropped.join("/")} 未提供 dtypePeak，已从 supportedDtypes 移除。`]
          : []),
      ],
    },
  };
  return device;
}

export function importTopology(raw: unknown): TopologySpec {
  const source = obj(raw);
  if (!source) throw new Error("拓扑定义必须是 JSON 对象");
  const cards = num(source, "cards", 0);
  const cardsPerDomain = num(source, "cardsPerDomain", 0);
  const intraBw = num(source, "intraBw", 0);
  if (cards <= 0 || cardsPerDomain <= 0 || intraBw <= 0) {
    throw new Error("拓扑需要正数 cards、cardsPerDomain、intraBw");
  }
  if (cardsPerDomain > cards || cards % cardsPerDomain !== 0) {
    throw new Error("cardsPerDomain 必须整除 cards");
  }
  const id = customId("custom-topology", source);
  if (TOPOLOGIES[id] && !id.startsWith("custom-topology")) {
    throw new Error(`拓扑 ID ${id} 与内置拓扑冲突`);
  }
  return {
    id,
    name: str(source, "name", id),
    cards,
    cardsPerDomain,
    intraBw,
    intraStartupS: num(source, "intraStartupS", 2e-6),
    interBw: typeof source.interBw === "number" && source.interBw > 0 ? source.interBw : null,
    interStartupS:
      typeof source.interStartupS === "number" && source.interStartupS >= 0
        ? source.interStartupS
        : typeof source.interBw === "number" && source.interBw > 0
          ? 2e-6
          : null,
    verified: false,
    support: "partial",
    source: str(source, "source", "用户导入拓扑定义"),
  };
}

export function importHardware(raw: unknown): ImportHardwareResult {
  const source = obj(raw);
  const warnings: string[] = [];
  const deviceInputs = Array.isArray(raw)
    ? raw
    : source && Array.isArray(source.devices)
      ? source.devices
      : source && (source.memoryBytes || source.denseFlops)
        ? [raw]
        : [];
  const topologyInputs =
    source && Array.isArray(source.topologies)
      ? source.topologies
      : source && (source.cards || source.cardsPerDomain)
        ? [raw]
        : [];
  if (deviceInputs.length === 0 && topologyInputs.length === 0) {
    throw new Error("未找到 devices 或 topologies 数组");
  }
  const devices: DeviceSpec[] = [];
  const topologies: TopologySpec[] = [];
  for (const item of deviceInputs) {
    try {
      const device = importDevice(item);
      DEVICES[device.id] = device;
      devices.push(device);
    } catch (error) {
      warnings.push(`设备导入失败：${error instanceof Error ? error.message : String(error)}`);
    }
  }
  for (const item of topologyInputs) {
    try {
      const topology = importTopology(item);
      TOPOLOGIES[topology.id] = topology;
      topologies.push(topology);
    } catch (error) {
      warnings.push(`拓扑导入失败：${error instanceof Error ? error.message : String(error)}`);
    }
  }
  saveCustomHardware();
  return { devices, topologies, warnings };
}

export function customHardwareBundle(): { devices: DeviceSpec[]; topologies: TopologySpec[] } {
  return {
    devices: Object.values(DEVICES).filter((device) => device.id.startsWith("custom-device-")),
    topologies: Object.values(TOPOLOGIES).filter((topology) =>
      topology.id.startsWith("custom-topology-"),
    ),
  };
}

export function removeCustomDevice(id: string): boolean {
  if (!id.startsWith("custom-device-") || !DEVICES[id]) return false;
  delete DEVICES[id];
  saveCustomHardware();
  return true;
}

export function removeCustomTopology(id: string): boolean {
  if (!id.startsWith("custom-topology-") || !TOPOLOGIES[id]) return false;
  delete TOPOLOGIES[id];
  saveCustomHardware();
  return true;
}

export function loadCustomHardware(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const deviceRaw = localStorage.getItem(DEVICE_KEY);
    if (deviceRaw) {
      const parsed = JSON.parse(deviceRaw) as unknown;
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          const record = obj(item);
          if (!record || typeof record.id !== "string" || !record.id.startsWith("custom-device-")) {
            continue;
          }
          if (
            typeof record.memoryBytes !== "number" ||
            record.memoryBytes <= 0 ||
            typeof record.denseFlops !== "number" ||
            record.denseFlops <= 0 ||
            typeof record.hbmBw !== "number" ||
            record.hbmBw <= 0
          ) {
            continue;
          }
          DEVICES[record.id] = record as unknown as DeviceSpec;
        }
      }
    }
    const topologyRaw = localStorage.getItem(TOPOLOGY_KEY);
    if (topologyRaw) {
      const parsed = JSON.parse(topologyRaw) as unknown;
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          const record = obj(item);
          if (
            !record ||
            typeof record.id !== "string" ||
            !record.id.startsWith("custom-topology-")
          ) {
            continue;
          }
          if (
            typeof record.cards !== "number" ||
            record.cards <= 0 ||
            typeof record.cardsPerDomain !== "number" ||
            record.cardsPerDomain <= 0 ||
            typeof record.intraBw !== "number" ||
            record.intraBw <= 0
          ) {
            continue;
          }
          TOPOLOGIES[record.id] = record as unknown as TopologySpec;
        }
      }
    }
  } catch {
    // Corrupt storage is ignored; built-ins remain available.
  }
}

function saveCustomHardware(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const devices = Object.values(DEVICES).filter((device) => device.id.startsWith("custom-device-"));
    const topologies = Object.values(TOPOLOGIES).filter((topology) =>
      topology.id.startsWith("custom-topology-"),
    );
    localStorage.setItem(DEVICE_KEY, JSON.stringify(devices));
    localStorage.setItem(TOPOLOGY_KEY, JSON.stringify(topologies));
  } catch {
    // Storage may be unavailable; custom assets stay in memory.
  }
}
