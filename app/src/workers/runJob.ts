import { asReason } from "../schema/errors";
import { SceneValidationError, parseScene } from "../schema/scene";
import { estimateCandidate, scanCandidates, scanScene } from "../core/engine";
import { searchPd } from "../search/pd";
import { hardwareSensitivity, sequenceSensitivity, epSensitivity, batchSensitivity, precisionSensitivity } from "../search/sensitivity";
import { simulateReplay } from "../replay/simulator";
import { getEfficiency } from "../catalog";
import type { Candidate, RejectionSummary } from "../schema/types";
import type { SensitivityRow } from "../search/sensitivity";
import type { ReplyMsg, RunRequest } from "./messages";

const delay = (ms = 0) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export async function executeJob(
  message: RunRequest,
  emit: (reply: ReplyMsg) => void,
  cancelled: () => boolean,
): Promise<void> {
  const runId = message.runId;
  const check = () => {
    if (cancelled()) {
      emit({ type: "cancelled", runId });
      return true;
    }
    return false;
  };
  try {
    if (check()) return;
    const scene = parseScene(message.scene);
    const options = message.options;
    if (message.job === "single") {
      const deviceId = options.deviceId ?? scene.devices[0];
      const candidate = estimateCandidate({
        scene,
        deviceId,
        parallel: options.parallel,
        batchPerReplica: options.batchPerReplica,
      });
      emit({
        type: "partial",
        runId,
        batchId: 0,
        done: 1,
        total: 1,
        rows: [candidate],
      });
      emit({ type: "done", runId, candidates: [candidate], rejected: [], coverage: null });
      return;
    }
    if (message.job === "scan") {
      const stream = scanCandidates(scene, {
        maxCandidates: options.maxCandidates ?? 240,
        grid: options.scanGrid,
      });
      const chunkSize = 10;
      let batch: Candidate[] = [];
      let received = 0;
      let batchId = 0;
      let step = stream.next();
      while (!step.done) {
        if (check()) return;
        batch.push(step.value);
        received++;
        if (batch.length >= chunkSize) {
          emit({
            type: "partial",
            runId,
            batchId: batchId++,
            done: received,
            total: null,
            rows: batch,
          });
          batch = [];
          await delay();
        }
        step = stream.next();
      }
      if (batch.length > 0) {
        emit({
          type: "partial",
          runId,
          batchId: batchId++,
          done: received,
          total: null,
          rows: batch,
        });
      }
      if (check()) return;
      emit({
        type: "done",
        runId,
        candidates: step.value.candidates,
        rejected: step.value.rejected,
        coverage: step.value.coverage,
      });
      return;
    }
    if (message.job === "pd") {
      const pCandidatesInit = options.pCandidates ?? [];
      const dCandidatesInit = options.dCandidates ?? [];
      let pCandidates = pCandidatesInit;
      let dCandidates = dCandidatesInit;
      const rejected: RejectionSummary[] = [];
      const pdGrid = {
        tp: [1, 2, 4, 8],
        pp: [1, 2, 4],
        dp: [1, 2, 4],
        pcp: [1, 2, 4],
        dcp: [1, 2, 4],
        ep: [1, 2, 4, 8, 16, 32],
        batch: [1, 2, 4, 8],
      };
      if (options.deepSearch || pCandidates.length === 0) {
        const scan = scanScene(
          { ...scene, devices: [scene.pd.pDeviceId] },
          { maxCandidates: options.maxCandidates ?? 160, grid: pdGrid },
        );
        pCandidates = scan.candidates;
        rejected.push(...scan.rejected);
      }
      if (options.deepSearch || dCandidates.length === 0) {
        const scan = scanScene(
          { ...scene, devices: [scene.pd.dDeviceId] },
          { maxCandidates: options.maxCandidates ?? 160, grid: pdGrid },
        );
        dCandidates = scan.candidates;
        rejected.push(...scan.rejected);
      }
      if (check()) return;
      const efficiency = getEfficiency(scene.efficiencyId);
      const result = searchPd(scene, pCandidates, dCandidates, {
        budget: options.budget ?? scene.pd.budget,
        step: options.step ?? 8,
        linkGBs: options.linkGBs ?? scene.pd.linkGBs,
        setupUs: options.setupUs ?? scene.pd.setupUs,
        arrivalRps: options.arrivalRps ?? scene.workload.arrivalRps,
        firstToken: options.firstToken ?? scene.runtime.firstToken,
        slo: scene.slo,
        netEfficiency: scene.mode === "theory" ? 1 : efficiency.network,
        maxResults: options.maxResults ?? 40,
      });
      emit({
        type: "done",
        runId,
        rejected,
        coverage: null,
        pd: result.candidates,
      });
      return;
    }
    if (message.job === "replay") {
      if (!options.replayPlan || !options.requests) {
        throw new Error("replay 缺少 replayPlan 或 requests");
      }
      const replay = simulateReplay(
        options.replayPlan,
        options.requests,
        scene,
        options.replayOptions ?? {},
      );
      if (check()) return;
      emit({ type: "done", runId, replay });
      return;
    }
    if (message.job === "sensitivity") {
      const request = options.sensitivity;
      if (!request) throw new Error("sensitivity 缺少参数");
      let rows: SensitivityRow[];
      if (request.kind === "hardware") {
        rows = hardwareSensitivity(
          scene,
          request.deviceId,
          undefined,
          request.multipliers,
        );
      } else if (request.kind === "sequence") {
        rows = sequenceSensitivity(scene, request.deviceId, request.lengths);
      } else if (request.kind === "batch") {
        rows = batchSensitivity(scene, request.deviceId, request.batches);
      } else if (request.kind === "precision") {
        rows = precisionSensitivity(scene, request.deviceId);
      } else {
        rows = epSensitivity(scene, request.deviceId, request.eps);
      }
      if (check()) return;
      for (let index = 0; index < rows.length; index++) {
        if (check()) return;
        emit({
          type: "partial",
          runId,
          batchId: index,
          done: index + 1,
          total: rows.length,
          rows: [],
          sensitivity: [rows[index]],
        });
        await delay();
      }
      if (check()) return;
      emit({ type: "done", runId, sensitivity: rows });
      return;
    }
    throw new Error(`未知任务 ${String(message.job)}`);
  } catch (error) {
    if (error instanceof SceneValidationError && error.reasons.length > 0) {
      const why = error.reasons[0];
      emit({
        type: "error",
        runId,
        code: why.code,
        path: why.path,
        message: error.reasons.map((item) => `${item.path}: ${item.detail}`).join("; "),
      });
      return;
    }
    const why = asReason(error);
    emit({ type: "error", runId, code: why.code, path: why.path, message: why.detail });
  }
}
