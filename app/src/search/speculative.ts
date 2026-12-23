import type { Candidate, Parallel, Scene } from "../schema/types";
import { estimateCandidate, expectedSpeculativeTokens } from "../core/engine";
import { getModel } from "../catalog";
import { hashObject } from "../schema/hash";

export interface SpeculativePoint {
  draftSteps: number;
  acceptance: number;
  batch: number;
  tokensPerStep: number;
  candidate: Candidate;
  userTps: number | null;
  perGpuTps: number | null;
}

export interface SpeculativeSweepOptions {
  deviceId: string;
  draftSteps?: number;
  acceptance?: number;
  batches?: number[];
  parallel?: Parallel;
  maxBatch?: number;
}

function usable(candidate: Candidate): boolean {
  return (
    candidate.status !== "INVALID" &&
    candidate.status !== "OOM" &&
    candidate.status !== "UNSUPPORTED" &&
    candidate.status !== "UNKNOWN" &&
    candidate.tpotS !== null &&
    candidate.tpotS > 0 &&
    candidate.outputTps !== null
  );
}

/**
 * Sweep batch ladder under one (k, p) speculative setting. Each point uses the
 * same chain-acceptance model as the engine: E = 1 + p + ... + p^k, target
 * verify expansion (k+1 positions), draft-head rounds scaled by MTP/DSpark.
 */
export function speculativeSweep(
  scene: Scene,
  options: SpeculativeSweepOptions,
): SpeculativePoint[] {
  const model = getModel(scene.modelId);
  if (!model) return [];
  const k = Math.max(0, Math.floor(options.draftSteps ?? scene.runtime.draftSteps));
  const p = Math.min(1, Math.max(0, options.acceptance ?? scene.runtime.draftAcceptance));
  const maxBatch = Math.max(1, Math.floor(options.maxBatch ?? 256));
  const batches =
    options.batches ??
    (() => {
      const list: number[] = [];
      for (let batch = 1; batch <= maxBatch; batch *= 2) list.push(batch);
      if (!list.includes(maxBatch)) list.push(maxBatch);
      return list;
    })();
  const effectiveK = model.dspark ? Math.min(k, Math.max(1, model.dspark.blockSize)) : k;
  const tokensPerStep = expectedSpeculativeTokens(effectiveK, p);
  const points: SpeculativePoint[] = [];
  for (const batch of [...new Set(batches)].sort((a, b) => a - b)) {
    const speculativeScene: Scene = {
      ...scene,
      runtime: {
        ...scene.runtime,
        includeMtp: true,
        draftSteps: effectiveK,
        draftAcceptance: p,
      },
    };
    const candidate = estimateCandidate({
      scene: speculativeScene,
      deviceId: options.deviceId,
      parallel: options.parallel,
      batchPerReplica: batch,
      sceneHash: hashObject({
        scene: speculativeScene,
        deviceId: options.deviceId,
        parallel: options.parallel ?? scene.parallel,
        batch,
        speculative: true,
      }),
    });
    points.push({
      draftSteps: effectiveK,
      acceptance: p,
      batch,
      tokensPerStep,
      candidate,
      userTps: candidate.tpotS && candidate.tpotS > 0 ? 1 / candidate.tpotS : null,
      perGpuTps:
        candidate.outputTps === null
          ? null
          : candidate.outputTps / Math.max(1, candidate.cards),
    });
  }
  return points;
}

/** Non-dominated speculative operating points in (user TPS, per-GPU TPS). */
export function speculativeFrontier(points: SpeculativePoint[]): SpeculativePoint[] {
  const valid = points
    .filter((point) => usable(point.candidate) && point.userTps !== null && point.perGpuTps !== null)
    .sort((a, b) => {
      if (b.userTps! !== a.userTps!) return b.userTps! - a.userTps!;
      return b.perGpuTps! - a.perGpuTps!;
    });
  const result: SpeculativePoint[] = [];
  let bestY = -Infinity;
  let index = 0;
  while (index < valid.length) {
    const x = valid[index].userTps!;
    let groupEnd = index;
    let maxY = -Infinity;
    while (groupEnd < valid.length && valid[groupEnd].userTps! === x) {
      maxY = Math.max(maxY, valid[groupEnd].perGpuTps!);
      groupEnd++;
    }
    if (maxY > bestY) {
      bestY = maxY;
      for (let i = index; i < groupEnd; i++) {
        if (valid[i].perGpuTps! === maxY) result.push(valid[i]);
      }
    }
    index = groupEnd;
  }
  return result;
}
