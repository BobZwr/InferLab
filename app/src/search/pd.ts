import type {
  Candidate,
  PdCandidate,
  PdSide,
  Reason,
  Scene,
  SloConfig,
  Status,
} from "../schema/types";
import { reason } from "../schema/types";
import { ErrorCodes } from "../schema/errors";
import { hashObject } from "../schema/hash";
import { getDevice, getModel, getTopology } from "../catalog";
import { buildPlacement } from "../core/placement/ranks";
import { resolvePrecision } from "../core/ir/shapes";
import { kvPerRequestBytes, speculativeTokensPerStep } from "../core/engine";

export interface PdCapacityInput {
  qp: number;
  qd: number | null;
  qkv: number | null;
  targetRps?: number;
}

export interface PdCapacityResult {
  q: number;
  bottleneck: "P" | "D" | "KV";
  utilization: number | null;
  stable: boolean;
}

export function pdCapacity(input: PdCapacityInput): PdCapacityResult {
  const values: Array<["P" | "D" | "KV", number]> = [["P", input.qp]];
  if (input.qd !== null) values.push(["D", input.qd]);
  if (input.qkv !== null) values.push(["KV", input.qkv]);
  let best: ["P" | "D" | "KV", number] = values[0];
  for (const item of values) if (item[1] < best[1]) best = item;
  const q = best[1];
  const target = input.targetRps ?? 0;
  const utilization = q > 0 ? target / q : null;
  return {
    q,
    bottleneck: best[0],
    utilization,
    stable: target === 0 || (q > 0 && target < q),
  };
}

export interface PdExampleOptions {
  budget?: number;
  step?: number;
  pPromptTps?: number;
  dOutputTps?: number;
  prompt?: number;
  output?: number;
  kvBytes?: number;
  linkGBs?: number;
  setupS?: number;
}

export interface PdExampleRow {
  p: number;
  d: number;
  qp: number;
  qd: number;
  qkv: number;
  q: number;
  bottleneck: "P" | "D" | "KV";
}

export function pdExample(options: PdExampleOptions = {}): {
  rows: PdExampleRow[];
  best: PdExampleRow;
} {
  const budget = options.budget ?? 1024;
  const step = options.step ?? 8;
  const pPromptTps = options.pPromptTps ?? 4096;
  const dOutputTps = options.dOutputTps ?? 64;
  const prompt = options.prompt ?? 131072;
  const output = options.output ?? 1024;
  const kvBytes = options.kvBytes ?? 4e9;
  const linkBw = (options.linkGBs ?? 100) * 1e9;
  const setupS = options.setupS ?? 10e-6;
  const qkv = 1 / (setupS + kvBytes / linkBw);
  const rows: PdExampleRow[] = [];
  for (let p = step; p < budget; p += step) {
    const d = budget - p;
    const qp = (p * pPromptTps) / prompt;
    const qd = (d * dOutputTps) / output;
    const q = Math.min(qp, qd, qkv);
    const bottleneck: "P" | "D" | "KV" = q === qp ? "P" : q === qd ? "D" : "KV";
    rows.push({ p, d, qp, qd, qkv, q, bottleneck });
  }
  const best = rows.reduce((a, b) => (a.q >= b.q ? a : b), rows[0]);
  return { rows, best };
}

export interface PdSearchOptions {
  budget: number;
  step?: number;
  linkGBs: number;
  setupUs: number;
  arrivalRps: number;
  firstToken: "P" | "D";
  slo: SloConfig;
  netEfficiency?: number;
  maxResults?: number;
  maxSides?: number;
}

export interface PdSearchResult {
  candidates: PdCandidate[];
  considered: number;
  feasible: number;
}

function queueWaitP99(lambda: number, mu: number): { wait: number | null; stable: boolean } {
  if (lambda === 0) return { wait: 0, stable: true };
  if (!Number.isFinite(mu) || mu <= 0) return { wait: null, stable: false };
  const rho = lambda / mu;
  if (rho >= 1) return { wait: null, stable: false };
  return { wait: Math.max(0, Math.log(rho / 0.01) / (mu - lambda)), stable: true };
}

function sideOf(candidate: Candidate): PdSide {
  return {
    deviceId: candidate.deviceId,
    topologyId: candidate.plan.topologyId,
    parallel: candidate.plan.parallel,
    batchPerReplica: candidate.plan.batchPerReplica,
    world: candidate.plan.usedCards,
    instances: 1,
    usedCards: candidate.plan.usedCards,
    promptTps: candidate.promptTps,
    outputTps: candidate.outputTps,
    qps: candidate.qps,
    ttftS: candidate.ttftS,
    itlS: candidate.itlS,
    peakBytes: candidate.peakBytes,
    status: candidate.status,
  };
}

function kvBytesFor(scene: Scene, candidate: Candidate): number {
  const model = getModel(scene.modelId);
  const device = getDevice(candidate.deviceId);
  const topology = getTopology(candidate.plan.topologyId);
  if (!model || !device || !topology) return 0;
  const precision = resolvePrecision(scene.precision, device);
  // KV size follows the candidate's actual TP/PCP/DCP layout, not the frozen
  // scene baseline used to generate the candidate pool.
  const placement = buildPlacement(
    { ...scene, parallel: candidate.plan.parallel },
    model,
    device,
    topology,
    precision,
  );
  return kvPerRequestBytes(
    placement,
    scene.workload.prompt + scene.runtime.prefixTokens,
    scene.runtime.includeMtp !== false,
    scene.runtime.sparseKvInt8 === true,
  );
}

export function searchPd(
  scene: Scene,
  pCandidates: Candidate[],
  dCandidates: Candidate[],
  options: PdSearchOptions,
): PdSearchResult {
  const step = Math.max(1, options.step ?? 8);
  const netEff = options.netEfficiency ?? 1;
  const linkBw = Math.max(0, options.linkGBs * 1e9 * netEff);
  const setupS = options.setupUs / 1e6;
  const maxSides = Math.max(1, options.maxSides ?? 12);
  const model = getModel(scene.modelId);
  const speculativeTokens = model ? speculativeTokensPerStep(scene, model) : 1;
  const usable = (candidate: Candidate) =>
    candidate.status === "OK" || candidate.status === "SLO_FAIL";
  const pPool = pCandidates
    .filter(usable)
    .filter((candidate) => candidate.promptTps !== null)
    .sort((a, b) => (b.qps ?? 0) - (a.qps ?? 0))
    .slice(0, maxSides);
  const dPool = dCandidates
    .filter(usable)
    .filter((candidate) => candidate.outputTps !== null)
    .sort((a, b) => (b.qps ?? 0) - (a.qps ?? 0))
    .slice(0, maxSides);
  const out: PdCandidate[] = [];
  let considered = 0;
  for (const p of pPool) {
    const pWorld = Math.max(1, p.plan.usedCards);
    const pQps = (p.promptTps ?? 0) / scene.workload.prompt;
    const pKvBytes = kvBytesFor(scene, p);
    const dWorkTokens =
      options.firstToken === "D"
        ? scene.workload.output
        : Math.max(0, scene.workload.output - 1);
    for (const d of dPool) {
      const dWorld = Math.max(1, d.plan.usedCards);
      const dQps = dWorkTokens > 0 ? (d.outputTps ?? 0) / dWorkTokens : Infinity;
      for (let pBudget = step; pBudget <= options.budget - step; pBudget += step) {
        const dBudget = options.budget - pBudget;
        const instancesP = Math.floor(pBudget / pWorld);
        const instancesD = Math.floor(dBudget / dWorld);
        if (instancesP <= 0 || instancesD <= 0) continue;
        considered++;
        const qp = instancesP * pQps;
        const qd = dWorkTokens > 0 ? instancesD * dQps : Infinity;
        const channels = Math.max(1, Math.min(instancesP, instancesD));
        const singleChannel = pKvBytes > 0 ? 1 / (setupS + pKvBytes / Math.max(1, linkBw)) : Infinity;
        const bandwidthCap = pKvBytes > 0 ? linkBw / pKvBytes : Infinity;
        const qkv = Math.min(channels * singleChannel, bandwidthCap);
        const q = Math.min(qp, qd, qkv);
        const bottleneck: "P" | "D" | "KV" =
          q === qp ? "P" : q === qd ? "D" : "KV";
        const waitP = queueWaitP99(options.arrivalRps, qp);
        const waitD = dWorkTokens > 0 ? queueWaitP99(options.arrivalRps, qd) : { wait: 0, stable: true };
        const handoffS = setupS + (pKvBytes > 0 ? pKvBytes / Math.max(1, linkBw) : 0);
        const serviceTtft =
          options.firstToken === "D"
            ? (p.prefillBatchS ?? 0) + handoffS + (d.itlS ?? 0) * speculativeTokens
            : p.serviceTtftS ?? p.prefillBatchS;
        const ttft =
          serviceTtft !== null && waitP.stable && waitP.wait !== null
            ? serviceTtft + waitP.wait
            : null;
        const itl = d.itlS;
        const e2e =
          ttft !== null && itl !== null
            ? ttft + Math.max(0, scene.workload.output - 1) * itl
            : null;
        const reasons: Reason[] = [];
        let status: Status = "OK";
        if (!waitP.stable || !waitD.stable) {
          status = "SLO_FAIL";
          reasons.push(
            reason(
              ErrorCodes.queueUnstable,
              "pd",
              `P=${waitP.stable ? "稳定" : "不稳定"}，D=${waitD.stable ? "稳定" : "不稳定"}`,
            ),
          );
        }
        if (options.slo.ttftP99Ms !== null && ttft !== null && ttft * 1000 > options.slo.ttftP99Ms) {
          status = "SLO_FAIL";
          reasons.push(
            reason(ErrorCodes.sloTtft, "slo.ttftP99Ms", `TTFT p99 ${(ttft * 1000).toFixed(1)} ms`),
          );
        }
        if (options.slo.itlP99Ms !== null && itl !== null && itl * 1000 > options.slo.itlP99Ms) {
          status = "SLO_FAIL";
          reasons.push(
            reason(ErrorCodes.sloItl, "slo.itlP99Ms", `ITL ${(itl * 1000).toFixed(2)} ms`),
          );
        }
        if (options.slo.e2eP99Ms !== null && e2e !== null && e2e * 1000 > options.slo.e2eP99Ms) {
          status = "SLO_FAIL";
          reasons.push(
            reason(ErrorCodes.sloE2e, "slo.e2eP99Ms", `E2E p99 ${(e2e * 1000).toFixed(1)} ms`),
          );
        }
        const pSide = { ...sideOf(p), instances: instancesP, usedCards: instancesP * pWorld };
        const dSide = { ...sideOf(d), instances: instancesD, usedCards: instancesD * dWorld };
        out.push({
          id: hashObject({
            p: p.plan.id,
            d: d.plan.id,
            pBudget,
            dBudget,
          }).slice(0, 16),
          pBudget,
          dBudget,
          p: pSide,
          d: dSide,
          qp,
          qd: Number.isFinite(qd) ? qd : null,
          qkv: Number.isFinite(qkv) ? qkv : null,
          q: Number.isFinite(q) ? q : null,
          bottleneck,
          remainingCards:
            options.budget - instancesP * pWorld - instancesD * dWorld,
          kvBytesPerRequest: pKvBytes,
          status,
          reasons,
          ttftS: ttft,
          itlS: itl,
          e2eS: e2e,
        });
      }
    }
  }
  out.sort((a, b) => {
    const qa = a.q ?? -1;
    const qb = b.q ?? -1;
    if (qb !== qa) return qb - qa;
    const usedA = a.p.usedCards + a.d.usedCards;
    const usedB = b.p.usedCards + b.d.usedCards;
    if (usedA !== usedB) return usedA - usedB;
    const e2eA = a.e2eS ?? Infinity;
    const e2eB = b.e2eS ?? Infinity;
    if (e2eA !== e2eB) return e2eA - e2eB;
    return a.id.localeCompare(b.id);
  });
  const maxResults = options.maxResults ?? 40;
  const candidates = out.slice(0, maxResults);
  return {
    candidates,
    considered,
    feasible: out.filter((candidate) => candidate.status === "OK").length,
  };
}
