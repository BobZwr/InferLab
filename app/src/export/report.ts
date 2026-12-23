import type { Candidate, RejectionSummary, Scene, ScanCoverage } from "../schema/types";
import { hashObject } from "../schema/hash";
import { getDevice, getEfficiency, getModel, getTopology } from "../catalog";
import { buildMemoryModuleRows } from "../core/memoryModules";

export const APP_VERSION = "1.0.0";
export const ENGINE_VERSION = "engine-1.0.0";
export const BUILD_ID = "offline";

export interface ReportInput {
  runId: string;
  scene: Scene;
  sceneHash: string;
  candidates: Candidate[];
  selected: Candidate | null;
  rejected: RejectionSummary[];
  coverage: ScanCoverage | null;
  searchSpace: string;
  traceSummary?: Record<string, unknown> | null;
  measuredSummary?: Record<string, unknown> | null;
  generatedAt?: string;
}

function assetSnapshot(scene: Scene): Record<string, unknown> {
  const model = getModel(scene.modelId);
  const topology = getTopology(scene.topologyId);
  const efficiency = getEfficiency(scene.efficiencyId);
  return {
    model: model
      ? {
          ...model,
          custom: model.id.startsWith("custom-"),
        }
      : null,
    devices: scene.devices.map((id) => {
      const device = getDevice(id);
      return device
        ? {
            ...device,
            custom: device.id.startsWith("custom-device-"),
          }
        : { id, missing: true };
    }),
    topology: topology
      ? {
          ...topology,
          custom: topology.id.startsWith("custom-topology-"),
        }
      : null,
    efficiency: {
      ...efficiency,
      custom: !["theory-v1", "assumed-v1", "conservative-v1", "balanced-v1", "aggressive-v1"].includes(
        efficiency.id,
      ),
    },
  };
}

export function buildReport(input: ReportInput): Record<string, unknown> {
  const selected = input.selected;
  const assets = assetSnapshot(input.scene);
  return {
    reportVersion: 2,
    schemaVersion: 1,
    engineVersion: ENGINE_VERSION,
    appVersion: APP_VERSION,
    buildId: BUILD_ID,
    generatedAt: input.generatedAt ?? new Date(0).toISOString(),
    runId: input.runId,
    scene: input.scene,
    sceneHash: input.sceneHash,
    assets,
    assetHash: hashObject(assets),
    assumptions: {
      firstToken: input.scene.runtime.firstToken,
      internalUnits: "second, byte, FLOP, unidirectional B/s",
      dispatchTail: "0（未校准）",
      kFill: "4-stage proxy（K/(4×tile.k)）",
      mode: input.scene.mode,
      efficiency: getEfficiency(input.scene.efficiencyId).id,
      utilization:
        "MFU/MBU 为算子账效率：分母为算子账时长，不含排队、请求间隙和跨算子调度空洞；不是集群端到端实测值。",
    },
    seed: input.scene.seed,
    searchSpace: input.searchSpace,
    coverage: input.coverage,
    rejected: input.rejected,
    candidates: input.candidates.map((candidate) => ({
      id: candidate.id,
      deviceId: candidate.deviceId,
      plan: candidate.plan,
      status: candidate.status,
      peakBytes: candidate.peakBytes,
      systemPeakBytes: candidate.systemPeakBytes,
      ttftS: candidate.ttftS,
      serviceTtftS: candidate.serviceTtftS,
      queueWaitS: candidate.queueWaitS,
      tpotS: candidate.tpotS,
      itlS: candidate.itlS,
      e2eS: candidate.e2eS,
      promptTps: candidate.promptTps,
      outputTps: candidate.outputTps,
      qps: candidate.qps,
      singleUserTps: candidate.singleUserTps,
      prefillMfu: candidate.prefillMfu,
      prefillMbu: candidate.prefillMbu,
      prefillMcu: candidate.prefillMcu,
      prefillCbu: candidate.prefillCbu,
      decodeMfu: candidate.decodeMfu,
      decodeMbu: candidate.decodeMbu,
      decodeMcu: candidate.decodeMcu,
      decodeCbu: candidate.decodeCbu,
      decodeComputeIntensity: candidate.decodeComputeIntensity,
      decodeFlopsPerCapacity: candidate.decodeFlopsPerCapacity,
      decodeFlopsPerCapacityS: candidate.decodeFlopsPerCapacityS,
      decodeBandwidthPerCapacity: candidate.decodeBandwidthPerCapacity,
      decodeBandwidthPerCapacityS: candidate.decodeBandwidthPerCapacityS,
      decodeFlopsPerComm: candidate.decodeFlopsPerComm,
      decodeFp8EquivalentFlops: candidate.decodeFp8EquivalentFlops,
      decodeInt8EquivalentFlops: candidate.decodeInt8EquivalentFlops,
      decodeFlopsBreakdown: candidate.decodeFlopsBreakdown,
      bottleneck: candidate.bottleneck,
      reasons: candidate.reasons,
      warnings: candidate.warnings,
    })),
    selected: selected
      ? {
          id: selected.id,
          plan: selected.plan,
          status: selected.status,
          peakBytes: selected.peakBytes,
          systemPeakBytes: selected.systemPeakBytes,
          peakBreakdown: selected.peakBreakdown,
          memoryModules: (() => {
            const model = getModel(input.scene.modelId);
            return model ? buildMemoryModuleRows(selected, model) : [];
          })(),
          prefillMfu: selected.prefillMfu,
          prefillMbu: selected.prefillMbu,
          prefillMcu: selected.prefillMcu,
          prefillCbu: selected.prefillCbu,
          decodeMfu: selected.decodeMfu,
          decodeMbu: selected.decodeMbu,
          decodeMcu: selected.decodeMcu,
          decodeCbu: selected.decodeCbu,
          decodeComputeIntensity: selected.decodeComputeIntensity,
          decodeFlopsPerCapacity: selected.decodeFlopsPerCapacity,
          decodeFlopsPerCapacityS: selected.decodeFlopsPerCapacityS,
          decodeBandwidthPerCapacity: selected.decodeBandwidthPerCapacity,
          decodeBandwidthPerCapacityS: selected.decodeBandwidthPerCapacityS,
          decodeFlopsPerComm: selected.decodeFlopsPerComm,
          decodeFp8EquivalentFlops: selected.decodeFp8EquivalentFlops,
          decodeInt8EquivalentFlops: selected.decodeInt8EquivalentFlops,
          decodeFlopsBreakdown: selected.decodeFlopsBreakdown,
          fusionSavings: selected.fusionSavings,
          opCosts: selected.opCosts,
          reasons: selected.reasons,
          warnings: selected.warnings,
        }
      : null,
    trace: input.traceSummary ?? null,
    measured: input.measuredSummary ?? null,
    disclaimers: [
      "合成资产结果不可用于采购或部署决策。",
      "默认不包含原始请求、提示词和私有标识。",
      "复算需要相同的场景、资产版本、效率档和哈希。",
    ],
  };
}

export interface ReportValidation {
  errors: string[];
  warnings: string[];
}

export function validateReport(raw: unknown): ReportValidation {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    return { errors: ["报告必须是 JSON 对象"], warnings };
  }
  const report = raw as Record<string, unknown>;
  if (typeof report.reportVersion === "number" && report.reportVersion > 2) {
    errors.push(`不支持的 reportVersion ${report.reportVersion}`);
  }
  const scene = report.scene;
  if (typeof scene !== "object" || scene === null || Array.isArray(scene)) {
    errors.push("报告缺少 scene 对象");
  }
  if (typeof report.sceneHash === "string" && scene && typeof scene === "object") {
    if (hashObject(scene) !== report.sceneHash) {
      warnings.push("sceneHash 与当前 scene 不一致；报告可能被编辑或来自不同版本");
    }
  }
  const assets = report.assets;
  if (typeof assets === "object" && assets !== null && !Array.isArray(assets)) {
    if (typeof report.assetHash === "string" && hashObject(assets) !== report.assetHash) {
      warnings.push("assetHash 与报告内 assets 不一致");
    }
    const assetRecord = assets as Record<string, unknown>;
    const model = assetRecord.model as Record<string, unknown> | null;
    if (model && typeof model.id === "string" && !getModel(model.id)) {
      errors.push(`报告引用的模型 ${model.id} 不在当前目录；先导入模型或资产包`);
    }
    if (Array.isArray(assetRecord.devices)) {
      for (const item of assetRecord.devices) {
        if (
          typeof item === "object" &&
          item !== null &&
          typeof (item as Record<string, unknown>).id === "string" &&
          !getDevice(String((item as Record<string, unknown>).id))
        ) {
          errors.push(`报告引用的设备 ${String((item as Record<string, unknown>).id)} 不在当前目录`);
        }
      }
    }
    const topology = assetRecord.topology as Record<string, unknown> | null;
    if (topology && typeof topology.id === "string" && !getTopology(topology.id)) {
      errors.push(`报告引用的拓扑 ${topology.id} 不在当前目录`);
    }
  }
  return { errors, warnings };
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadJson(filename: string, data: unknown): void {
  downloadBlob(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    filename,
  );
}
