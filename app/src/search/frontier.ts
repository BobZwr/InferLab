import type { Candidate, Phase } from "../schema/types";

export interface FrontierOptions {
  visibleDevices?: Set<string>;
  sloOnly?: boolean;
  includeOom?: boolean;
}

export interface FrontierPoint {
  candidate: Candidate;
  x: number;
  y: number;
}

function usable(candidate: Candidate, options: FrontierOptions): boolean {
  if (options.visibleDevices && !options.visibleDevices.has(candidate.deviceId)) return false;
  if (candidate.status === "INVALID" || candidate.status === "UNSUPPORTED" || candidate.status === "UNKNOWN") {
    return false;
  }
  if (!options.includeOom && candidate.status === "OOM") return false;
  if (options.sloOnly && candidate.status === "SLO_FAIL") return false;
  return true;
}

export function frontierPoint(candidate: Candidate, phase: Phase): FrontierPoint | null {
  if (!candidate.plan.usedCards || candidate.plan.usedCards <= 0) return null;
  if (phase === "P") {
    if (candidate.ttftS === null || candidate.promptTps === null) return null;
    if (!Number.isFinite(candidate.ttftS) || candidate.ttftS <= 0) return null;
    return {
      candidate,
      x: candidate.ttftS,
      y: candidate.promptTps / candidate.plan.usedCards,
    };
  }
  if (candidate.tpotS === null || candidate.tpotS <= 0 || candidate.outputTps === null) return null;
  return {
    candidate,
    x: 1 / candidate.tpotS,
    y: candidate.outputTps / candidate.plan.usedCards,
  };
}

/**
 * P: x = TTFT (smaller better), y = prompt tok/s/card (larger better).
 * D: x = single-user tok/s (larger better), y = output tok/s/card (larger better).
 * Sort x from best to worst; for equal x keep the max y group; keep only strict y records.
 */
export function paretoFrontier(
  candidates: Candidate[],
  phase: Phase,
  options: FrontierOptions = {},
): Candidate[] {
  const points = candidates
    .filter((candidate) => usable(candidate, options))
    .map((candidate) => frontierPoint(candidate, phase))
    .filter((point): point is FrontierPoint => point !== null);
  points.sort((a, b) => {
    const xOrder = phase === "P" ? a.x - b.x : b.x - a.x;
    if (xOrder !== 0) return xOrder;
    return b.y - a.y;
  });
  const result: Candidate[] = [];
  let bestY = -Infinity;
  let index = 0;
  while (index < points.length) {
    const x = points[index].x;
    let groupEnd = index;
    let maxY = -Infinity;
    while (groupEnd < points.length && points[groupEnd].x === x) {
      maxY = Math.max(maxY, points[groupEnd].y);
      groupEnd++;
    }
    if (maxY > bestY) {
      bestY = maxY;
      for (let i = index; i < groupEnd; i++) {
        if (points[i].y === maxY) result.push(points[i].candidate);
      }
    }
    index = groupEnd;
  }
  return result;
}

export function isDominated(a: FrontierPoint, b: FrontierPoint, phase: Phase): boolean {
  if (phase === "P") {
    return a.x >= b.x && a.y <= b.y && (a.x > b.x || a.y < b.y);
  }
  return a.x <= b.x && a.y <= b.y && (a.x < b.x || a.y < b.y);
}
