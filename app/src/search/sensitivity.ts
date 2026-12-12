import type { Candidate, DeviceSpec, Scene, TopologySpec } from "../schema/types";
import { hashObject } from "../schema/hash";
import { getDevice, getTopology } from "../catalog";
import { estimateCandidate } from "../core/engine";

export type SensitivityMetric = "compute" | "vector" | "hbm" | "l2" | "capacity" | "comm";

export interface SensitivityRow {
  id: string;
  metric: SensitivityMetric | "sequence" | "ep" | "batch" | "precision";
  label: string;
  x: number;
  candidate: Candidate;
}

function cloneDevice(device: DeviceSpec): DeviceSpec {
  return {
    ...device,
    tile: { ...device.tile },
    dtypePeak: { ...device.dtypePeak },
    efficiency: { ...device.efficiency },
    supportedDtypes: [...device.supportedDtypes],
    nativeDtypes: [...device.nativeDtypes],
  };
}

function scaleDevice(device: DeviceSpec, metric: SensitivityMetric, multiplier: number): DeviceSpec {
  const clone = cloneDevice(device);
  if (metric === "compute") {
    clone.denseFlops *= multiplier;
    for (const key of Object.keys(clone.dtypePeak) as Array<keyof typeof clone.dtypePeak>) {
      const value = clone.dtypePeak[key];
      if (value) clone.dtypePeak[key] = value * multiplier;
    }
  } else if (metric === "vector") {
    clone.vectorFlops *= multiplier;
  } else if (metric === "hbm") {
    clone.hbmBw *= multiplier;
  } else if (metric === "l2") {
    clone.l2Bw *= multiplier;
  } else if (metric === "capacity") {
    clone.memoryBytes = Math.floor(clone.memoryBytes * multiplier);
  }
  return clone;
}

function scaleTopology(
  topology: TopologySpec,
  metric: SensitivityMetric,
  multiplier: number,
): TopologySpec {
  if (metric !== "comm") return topology;
  return {
    ...topology,
    intraBw: topology.intraBw * multiplier,
    interBw: topology.interBw === null ? null : topology.interBw * multiplier,
  };
}

export function hardwareSensitivity(
  scene: Scene,
  deviceId: string,
  metrics: SensitivityMetric[] = ["compute", "vector", "hbm", "l2", "capacity", "comm"],
  multipliers: number[] = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3],
): SensitivityRow[] {
  const device = getDevice(deviceId);
  const topology = getTopology(scene.topologyId);
  if (!device || !topology) return [];
  const rows: SensitivityRow[] = [];
  for (const metric of metrics) {
    for (const multiplier of multipliers) {
      const deviceOverride = scaleDevice(device, metric, multiplier);
      const topologyOverride = scaleTopology(topology, metric, multiplier);
      const candidate = estimateCandidate({
        scene,
        deviceId,
        deviceOverride,
        topologyOverride,
        sceneHash: hashObject({ scene, metric, multiplier, deviceId }),
      });
      rows.push({
        id: `${metric}-${multiplier}`,
        metric,
        label: `${metric} × ${multiplier}`,
        x: multiplier,
        candidate,
      });
    }
  }
  return rows;
}

export function sequenceSensitivity(
  scene: Scene,
  deviceId: string,
  lengths: number[] = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576],
): SensitivityRow[] {
  const rows: SensitivityRow[] = [];
  for (const prompt of lengths) {
    const cloned: Scene = {
      ...scene,
      workload: { ...scene.workload, prompt },
      runtime: {
        ...scene.runtime,
        prefixTokens: Math.min(scene.runtime.prefixTokens, prompt),
        chunkTokens: Math.min(scene.runtime.chunkTokens, prompt),
      },
    };
    const candidate = estimateCandidate({
      scene: cloned,
      deviceId,
      sceneHash: hashObject({ scene, prompt, deviceId }),
    });
    rows.push({
      id: `sequence-${prompt}`,
      metric: "sequence",
      label: `${prompt} tokens`,
      x: prompt,
      candidate,
    });
  }
  return rows;
}


export function batchSensitivity(
  scene: Scene,
  deviceId: string,
  batches: number[] = [1, 2, 4, 8, 16, 32, 64],
): SensitivityRow[] {
  return batches.map((batch) => {
    const candidate = estimateCandidate({
      scene,
      deviceId,
      batchPerReplica: batch,
      sceneHash: hashObject({ scene, batch, deviceId }),
    });
    return {
      id: `batch-${batch}`,
      metric: "batch",
      label: `batch ${batch}`,
      x: batch,
      candidate,
    };
  });
}

export function precisionSensitivity(
  scene: Scene,
  deviceId: string,
): SensitivityRow[] {
  const variants = [
    { label: "BF16 / BF16", precision: { w: "BF16", a: "BF16", q: "BF16", kv: "BF16", linear: "BF16" } },
    { label: "FP16 / FP16", precision: { w: "FP16", a: "FP16", q: "FP16", kv: "FP16", linear: "FP16" } },
    { label: "FP8 / FP8", precision: { w: "FP8", a: "FP8", q: "BF16", kv: "FP8", linear: "BF16" } },
    { label: "W4A8", precision: { w: "W4A8", a: "FP8", q: "BF16", kv: "FP8", linear: "BF16" } },
    { label: "MXFP4", precision: { w: "MXFP4", a: "MXFP4", q: "BF16", kv: "FP8", linear: "BF16" } },
    { label: "W4A4", precision: { w: "W4A4", a: "FP4", q: "BF16", kv: "FP8", linear: "BF16" } },
    { label: "KV FP8", precision: { w: "BF16", a: "BF16", q: "BF16", kv: "FP8", linear: "BF16" } },
  ] as const;
  return variants.map((variant, index) => {
    const cloned: Scene = {
      ...scene,
      precision: { ...variant.precision },
    };
    const candidate = estimateCandidate({
      scene: cloned,
      deviceId,
      sceneHash: hashObject({ scene, variant: variant.label, deviceId }),
    });
    return {
      id: `precision-${index}`,
      metric: "precision",
      label: variant.label,
      x: index + 1,
      candidate,
    };
  });
}

export function epSensitivity(
  scene: Scene,
  deviceId: string,
  eps: number[] = [1, 2, 4, 8, 16, 32, 64, 128, 256],
): SensitivityRow[] {
  const rows: SensitivityRow[] = [];
  for (const ep of eps) {
    const cloned: Scene = {
      ...scene,
      parallel: { ...scene.parallel, ep },
    };
    const candidate = estimateCandidate({
      scene: cloned,
      deviceId,
      sceneHash: hashObject({ scene, ep, deviceId }),
    });
    rows.push({
      id: `ep-${ep}`,
      metric: "ep",
      label: `EP ${ep}`,
      x: ep,
      candidate,
    });
  }
  return rows;
}
