import type { Candidate, RejectionSummary, Scene, ScanCoverage } from "../schema/types";
import { getDevice, getEfficiency, getModel, getTopology } from "../catalog";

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
          id: model.id,
          revision: model.revision,
          source: model.source,
          support: model.support,
          verified: model.verified,
          numLayers: model.numLayers,
          hidden: model.hidden,
          qHeads: model.qHeads,
          kvHeads: model.kvHeads,
          headDim: model.headDim,
          experts: model.experts,
        }
      : null,
    devices: scene.devices.map((id) => {
      const device = getDevice(id);
      return device
        ? {
            id: device.id,
            revision: device.revision,
            support: device.support,
            verified: device.verified,
            source: device.source,
            memoryBytes: device.memoryBytes,
            denseFlops: device.denseFlops,
            hbmBw: device.hbmBw,
            calibration: device.calibration ?? null,
          }
        : { id, missing: true };
    }),
    topology: topology
      ? {
          id: topology.id,
          cards: topology.cards,
          cardsPerDomain: topology.cardsPerDomain,
          intraBw: topology.intraBw,
          interBw: topology.interBw,
          verified: topology.verified,
        }
      : null,
    efficiency: {
      id: efficiency.id,
      assumed: efficiency.assumed,
      compute: efficiency.compute,
      hbm: efficiency.hbm,
      l2: efficiency.l2,
      network: efficiency.network,
      source: efficiency.source,
    },
  };
}

export function buildReport(input: ReportInput): Record<string, unknown> {
  const selected = input.selected;
  return {
    schemaVersion: 1,
    engineVersion: ENGINE_VERSION,
    appVersion: APP_VERSION,
    buildId: BUILD_ID,
    generatedAt: input.generatedAt ?? new Date(0).toISOString(),
    runId: input.runId,
    scene: input.scene,
    sceneHash: input.sceneHash,
    assets: assetSnapshot(input.scene),
    assumptions: {
      firstToken: input.scene.runtime.firstToken,
      internalUnits: "second, byte, FLOP, unidirectional B/s",
      dispatchTail: "0（未校准）",
      kFill: 0,
      mode: input.scene.mode,
      efficiency: getEfficiency(input.scene.efficiencyId).id,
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
      bottleneck: candidate.bottleneck,
      reasons: candidate.reasons,
      warnings: candidate.warnings,
    })),
    selected: selected
      ? {
          id: selected.id,
          plan: selected.plan,
          status: selected.status,
          peakBreakdown: selected.peakBreakdown,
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
