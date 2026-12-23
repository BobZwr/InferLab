import type {
  Candidate,
  Percentiles,
  ReplayEvent,
  ReplayResult,
  RequestRecord,
  Scene,
  TailRequest,
} from "../schema/types";
import { ErrorCodes, EstimatorError } from "../schema/errors";
import { getDevice, getModel, getTopology } from "../catalog";
import { buildPlacement } from "../core/placement/ranks";
import { resolvePrecision } from "../core/ir/shapes";
import { kvPerRequestBytes } from "../core/engine";
import { prefixHitTokens } from "../core/cache";
import { nearestRank } from "./statistics";

export interface ReplayPlan {
  mode: "mixed" | "split";
  mixed?: Candidate;
  p?: Candidate;
  d?: Candidate;
  pInstances?: number;
  dInstances?: number;
}

export interface ReplayOptions {
  chunkTokens?: number;
  blockTokens?: number;
  prefixTokens?: number;
  timeoutMs?: number;
  maxEvents?: number;
  maxTimeMs?: number;
}

type SimState =
  | "queued"
  | "prefilling"
  | "decoding"
  | "transferring"
  | "done"
  | "timeout"
  | "rejected";

interface SimRequest {
  rec: RequestRecord;
  state: SimState;
  admittedAt: number | null;
  queueWaitMs: number;
  cachedTokens: number;
  prefilled: number;
  emitted: number;
  targetOutput: number;
  firstTokenAt: number | null;
  lastTokenAt: number | null;
  finishAt: number | null;
  itl: number[];
  kvBytes: number;
}

interface SimEvent {
  time: number;
  priority: number;
  seq: number;
  kind: "arrival" | "prefill" | "decode" | "transfer";
  requestId?: string;
  tokens?: number;
}

class MinHeap {
  private items: SimEvent[] = [];

  get size(): number {
    return this.items.length;
  }

  push(event: SimEvent): void {
    this.items.push(event);
    this.bubbleUp(this.items.length - 1);
  }

  pop(): SimEvent | undefined {
    if (this.items.length === 0) return undefined;
    const top = this.items[0];
    const last = this.items.pop()!;
    if (this.items.length > 0) {
      this.items[0] = last;
      this.sinkDown(0);
    }
    return top;
  }

  private less(a: SimEvent, b: SimEvent): boolean {
    return a.time !== b.time
      ? a.time < b.time
      : a.priority !== b.priority
        ? a.priority < b.priority
        : a.seq < b.seq;
  }

  private bubbleUp(index: number): void {
    while (index > 0) {
      const parent = Math.floor((index - 1) / 2);
      if (!this.less(this.items[index], this.items[parent])) break;
      [this.items[index], this.items[parent]] = [this.items[parent], this.items[index]];
      index = parent;
    }
  }

  private sinkDown(index: number): void {
    const length = this.items.length;
    for (;;) {
      let smallest = index;
      const left = index * 2 + 1;
      const right = left + 1;
      if (left < length && this.less(this.items[left], this.items[smallest])) smallest = left;
      if (right < length && this.less(this.items[right], this.items[smallest])) smallest = right;
      if (smallest === index) return;
      [this.items[index], this.items[smallest]] = [this.items[smallest], this.items[index]];
      index = smallest;
    }
  }
}

function placementFor(scene: Scene, candidate: Candidate) {
  const model = getModel(scene.modelId);
  const device = getDevice(candidate.deviceId);
  const topology = getTopology(candidate.plan.topologyId);
  if (!model || !device || !topology) return null;
  const precision = resolvePrecision(scene.precision, device);
  return buildPlacement(
    { ...scene, parallel: candidate.plan.parallel },
    model,
    device,
    topology,
    precision,
  );
}

function kvCapacity(candidate: Candidate): number {
  const device = getDevice(candidate.deviceId);
  if (!device) return 0;
  const weights = candidate.peakBreakdown?.weightsBytes ?? 0;
  return Math.max(0, device.memoryBytes - weights);
}

function percentile(values: number[]): Percentiles {
  return {
    p50: nearestRank(values, 50),
    p90: nearestRank(values, 90),
    p99: nearestRank(values, 99),
    count: values.length,
  };
}

export function simulateReplay(
  plan: ReplayPlan,
  requests: RequestRecord[],
  scene: Scene,
  options: ReplayOptions = {},
): ReplayResult {
  if (requests.length === 0) {
    throw new EstimatorError(ErrorCodes.traceEmpty, "trace", "没有可回放的请求");
  }
  const mixed = plan.mode === "mixed" ? plan.mixed : undefined;
  const pCandidate = plan.mode === "split" ? plan.p : undefined;
  const dCandidate = plan.mode === "split" ? plan.d : undefined;
  if (plan.mode === "mixed" && !mixed) {
    throw new EstimatorError(ErrorCodes.traceParse, "replay.mixed", "混合回放缺少候选");
  }
  if (plan.mode === "split" && (!pCandidate || !dCandidate)) {
    throw new EstimatorError(ErrorCodes.traceParse, "replay.split", "分离回放缺少 P/D 候选");
  }
  const pService = pCandidate ?? mixed!;
  const dService = dCandidate ?? mixed!;
  const promptReference = Math.max(1, scene.workload.prompt);
  const batchP = Math.max(1, pService.plan.batchPerReplica);
  const batchD = Math.max(1, dService.plan.batchPerReplica);
  const chunkTokens = Math.max(1, options.chunkTokens ?? scene.runtime.chunkTokens);
  const blockTokens = Math.max(1, options.blockTokens ?? scene.runtime.blockTokens);
  const prefixTokens = Math.max(0, options.prefixTokens ?? scene.runtime.prefixTokens);
  const timeoutMs = options.timeoutMs ?? 120_000;
  const maxEvents = options.maxEvents ?? 200_000;
  const firstToken = scene.runtime.firstToken;
  const pWorld = pService.plan.usedCards;
  const dWorld = dService.plan.usedCards;
  const pReplicaCards = Math.max(1, pWorld / Math.max(1, pService.plan.parallel.dp));
  const dReplicaCards = Math.max(1, dWorld / Math.max(1, dService.plan.parallel.dp));
  const pInstances = Math.max(1, plan.pInstances ?? 1);
  const dInstances = Math.max(1, plan.dInstances ?? 1);
  const usedCards = pReplicaCards * pInstances + (plan.mode === "split" ? dReplicaCards * dInstances : 0);
  const pPlacement = placementFor(scene, pService);
  const dPlacement = plan.mode === "split" ? placementFor(scene, dService) : null;
  if (!pPlacement || (plan.mode === "split" && !dPlacement)) {
    throw new EstimatorError(
      ErrorCodes.unknownDevice,
      "replay.placement",
      "回放候选的设备/拓扑不在当前目录中",
    );
  }
  const kvFor = (tokens: number): number => {
    const pKv = kvPerRequestBytes(
      pPlacement,
      tokens,
      scene.runtime.includeMtp !== false,
      scene.runtime.sparseKvInt8 === true,
    );
    const dKv = dPlacement
      ? kvPerRequestBytes(
          dPlacement,
          tokens,
          scene.runtime.includeMtp !== false,
          scene.runtime.sparseKvInt8 === true,
        )
      : pKv;
    return Math.max(pKv, dKv);
  };
  // Split replay keeps a single software KV gauge. Use the smaller of the P/D
  // usable capacities so the estimate stays conservative when the two devices
  // differ.
  const pCapacity = kvCapacity(pService);
  const dCapacity = dPlacement ? kvCapacity(dService) : pCapacity;
  const availableKv = plan.mode === "split" ? Math.min(pCapacity, dCapacity) : pCapacity;
  const pingMs = plan.mode === "split" ? (scene.pd.setupUs / 1000) : 0;
  const linkBw = Math.max(1, scene.pd.linkGBs * 1e9);

  const prefillPerTokenS =
    (pService.prefillBatchS ?? 0) / Math.max(1, batchP * promptReference);
  const decodeBaseS = dService.decodeBatchS ?? dService.tpotS ?? 0;
  const prefillChunk = (tokens: number): number =>
    Math.max(1e-9, prefillPerTokenS * Math.max(1, tokens));
  const decodeStep = (count: number): number =>
    Math.max(1e-9, decodeBaseS * (Math.max(1, count) / batchD));

  const states = new Map<string, SimRequest>();
  const orderedRequests = [...requests].sort(
    (a, b) => a.arrivalMs - b.arrivalMs || a.line - b.line,
  );
  const order: SimRequest[] = orderedRequests.map((rec) => {
    const cached =
      rec.prefixId !== null
        ? Math.min(prefixHitTokens(prefixTokens, blockTokens), Math.max(0, rec.inputTokens - 1))
        : 0;
    const request: SimRequest = {
      rec,
      state: "queued",
      admittedAt: null,
      queueWaitMs: 0,
      cachedTokens: cached,
      prefilled: 0,
      emitted: 0,
      targetOutput: rec.outputTokens,
      firstTokenAt: null,
      lastTokenAt: null,
      finishAt: null,
      itl: [],
      kvBytes: kvFor(rec.inputTokens + rec.outputTokens),
    };
    states.set(rec.id, request);
    return request;
  });

  const heap = new MinHeap();
  let seq = 0;
  for (const request of order) {
    heap.push({
      time: request.rec.arrivalMs,
      priority: 4,
      seq: seq++,
      kind: "arrival",
      requestId: request.rec.id,
    });
  }
  let now = 0;
  let queueHead = 0;
  const running = new Map<string, SimRequest>();
  let runningKv = 0;
  let linkFreeAt = 0;
  let decodeQueued = false;
  let prefillQueuedFor: string | null = null;
  let peakConcurrency = 0;
  let peakQueue = 0;
  let admitted = 0;
  let completed = 0;
  let timedOut = 0;
  let rejected = 0;
  let invalidMemory = 0;
  const timeline: ReplayEvent[] = [];
  const warnings: string[] = [];
  if (plan.mode === "split") {
    warnings.push(`回放按单副本 P+D 模拟；P×${pInstances}、D×${dInstances} 仅用于卡数口径。`);
  } else {
    warnings.push("回放按单副本模拟；DP 副本按独立队列线性扩展，不改变每卡口径。");
  }
  if (prefixTokens > 0) {
    warnings.push("Prefix 命中按 blockTokens 对齐，至少重算末 token；远端加载排队未模拟。");
  }
  if (orderedRequests.some((request) => request.synthetic)) {
    warnings.push("请求集含合成流量；统计不能冒充原始 trace。");
  }

  const record = (type: string, requestId: string, detail: string) => {
    if (timeline.length >= 5000) return;
    timeline.push({ timeMs: now, type, requestId, detail });
  };

  const canFit = (request: SimRequest): boolean => {
    if (request.kvBytes > availableKv) return false;
    return runningKv + request.kvBytes <= availableKv;
  };

  const finish = (request: SimRequest, at: number) => {
    request.finishAt = at;
    request.state = "done";
    running.delete(request.rec.id);
    runningKv = Math.max(0, runningKv - request.kvBytes);
    completed++;
    record("finish", request.rec.id, `E2E ${(at - request.rec.arrivalMs).toFixed(2)} ms`);
  };

  const enterDecodeOrTransfer = (request: SimRequest) => {
    if (plan.mode === "split") {
      request.state = "transferring";
      // Only the prompt KV exists at handoff; generated-token KV is produced on D.
      const bytes = kvPerRequestBytes(
        pPlacement,
        request.rec.inputTokens,
        scene.runtime.includeMtp !== false,
        scene.runtime.sparseKvInt8 === true,
      );
      const transferS = (bytes / linkBw) * 1000 + pingMs;
      const start = Math.max(now, linkFreeAt);
      linkFreeAt = start + transferS;
      heap.push({
        time: start + transferS,
        priority: 2,
        seq: seq++,
        kind: "transfer",
        requestId: request.rec.id,
      });
      record("kv_ready", request.rec.id, `transfer ${(bytes / 1e9).toFixed(2)} GB`);
    } else {
      request.state = "decoding";
    }
  };

  let lastAction: "decode" | "prefill" | null = null;
  const pump = () => {
    while (queueHead < order.length) {
      const head = order[queueHead];
      if (head.state !== "queued") {
        queueHead++;
        continue;
      }
      if (now - head.rec.arrivalMs > timeoutMs) {
        head.state = "timeout";
        timedOut++;
        queueHead++;
        record("timeout", head.rec.id, `等待 ${(now - head.rec.arrivalMs).toFixed(0)} ms`);
        continue;
      }
      break;
    }
    if (decodeQueued || prefillQueuedFor !== null) return;
    const maxTotal = plan.mode === "split" ? batchP + batchD : batchP;
    while (running.size < maxTotal && queueHead < order.length) {
      if (plan.mode === "split") {
        const pActive = [...running.values()].filter(
          (item) => item.state === "prefilling" || item.state === "transferring",
        ).length;
        const dActive = [...running.values()].filter((item) => item.state === "decoding").length;
        if (pActive >= batchP || dActive >= batchD) break;
      }
      const request = order[queueHead];
      if (request.state !== "queued") {
        queueHead++;
        continue;
      }
      if (request.rec.arrivalMs > now) break;
      if (request.kvBytes > availableKv) {
        request.state = "rejected";
        rejected++;
        invalidMemory++;
        queueHead++;
        record("rejected", request.rec.id, "单请求 KV 超过可用显存");
        continue;
      }
      if (!canFit(request)) break;
      queueHead++;
      request.state = "prefilling";
      request.admittedAt = now;
      request.queueWaitMs = now - request.rec.arrivalMs;
      running.set(request.rec.id, request);
      runningKv += request.kvBytes;
      admitted++;
      peakConcurrency = Math.max(peakConcurrency, running.size);
      peakQueue = Math.max(peakQueue, order.filter((r) => r.state === "queued" && r.rec.arrivalMs <= now).length);
      record("admit", request.rec.id, `queue ${request.queueWaitMs.toFixed(2)} ms`);
    }
    const decoding = [...running.values()].filter((request) => request.state === "decoding");
    const prefilling = [...running.values()].filter((request) => request.state === "prefilling");
    const shouldPrefill =
      prefilling.length > 0 && (decoding.length === 0 || lastAction === "decode");
    if (shouldPrefill) {
      const request = prefilling[0];
      const remaining = request.rec.inputTokens - request.cachedTokens - request.prefilled;
      const tokens = Math.max(1, Math.min(chunkTokens, remaining));
      const cost = prefillChunk(tokens);
      heap.push({
        time: now + cost * 1000,
        priority: 1,
        seq: seq++,
        kind: "prefill",
        requestId: request.rec.id,
        tokens,
      });
      prefillQueuedFor = request.rec.id;
      lastAction = "prefill";
      return;
    }
    if (decoding.length > 0) {
      const cost = decodeStep(decoding.length);
      heap.push({
        time: now + cost * 1000,
        priority: 1,
        seq: seq++,
        kind: "decode",
      });
      decodeQueued = true;
      lastAction = "decode";
      return;
    }
    if (prefilling.length > 0) {
      const request = prefilling[0];
      const remaining = request.rec.inputTokens - request.cachedTokens - request.prefilled;
      const tokens = Math.max(1, Math.min(chunkTokens, remaining));
      const cost = prefillChunk(tokens);
      heap.push({
        time: now + cost * 1000,
        priority: 1,
        seq: seq++,
        kind: "prefill",
        requestId: request.rec.id,
        tokens,
      });
      prefillQueuedFor = request.rec.id;
      lastAction = "prefill";
    }
  };

  let guard = 0;
  const maxTime = options.maxTimeMs ?? 24 * 3600 * 1000;
  while (heap.size > 0) {
    if (++guard > maxEvents) {
      warnings.push(`事件数超过 ${maxEvents}，回放提前结束。`);
      break;
    }
    const event = heap.pop()!;
    now = Math.max(now, event.time);
    if (now > maxTime) {
      warnings.push("回放超过时间上限，提前结束。");
      break;
    }
    if (event.kind === "arrival") {
      const request = states.get(event.requestId!);
      if (request) {
        record("arrival", request.rec.id, `input ${request.rec.inputTokens}`);
        peakQueue = Math.max(peakQueue, order.filter((r) => r.state === "queued" && r.rec.arrivalMs <= now).length);
      }
      pump();
    } else if (event.kind === "prefill") {
      prefillQueuedFor = null;
      const request = event.requestId ? states.get(event.requestId) : undefined;
      if (request && request.state === "prefilling") {
        const tokens = event.tokens ?? chunkTokens;
        request.prefilled += tokens;
        record("prefill_chunk_done", request.rec.id, `${request.prefilled}/${request.rec.inputTokens}`);
        const remaining =
          request.rec.inputTokens - request.cachedTokens - request.prefilled;
        if (remaining > 0) {
          pump();
        } else {
          if (firstToken === "P" || plan.mode === "split") {
            if (firstToken === "P") {
              request.emitted = 1;
              request.firstTokenAt = now;
              request.lastTokenAt = now;
              record("emit", request.rec.id, "first token on P");
              if (request.emitted >= request.targetOutput) {
                finish(request, now);
                pump();
                continue;
              }
            }
            enterDecodeOrTransfer(request);
          } else {
            request.state = "decoding";
          }
          pump();
        }
      } else {
        pump();
      }
    } else if (event.kind === "decode") {
      decodeQueued = false;
      const decoding = [...running.values()].filter((request) => request.state === "decoding");
      for (const request of decoding) {
        const previous = request.lastTokenAt;
        request.emitted++;
        request.lastTokenAt = now;
        if (request.firstTokenAt === null) {
          request.firstTokenAt = now;
          record("emit", request.rec.id, "first token");
        } else if (previous !== null) {
          request.itl.push(now - previous);
        }
        if (request.emitted >= request.targetOutput) {
          finish(request, now);
        }
      }
      pump();
    } else if (event.kind === "transfer") {
      const request = event.requestId ? states.get(event.requestId) : undefined;
      if (request && request.state === "transferring") {
        request.state = "decoding";
        record("kv_ready", request.rec.id, "D decode ready");
      }
      pump();
    }
  }

  const finished = order.filter((request) => request.state === "done");
  const ttftValues = order
    .filter((request) => request.firstTokenAt !== null)
    .map((request) => request.firstTokenAt! - request.rec.arrivalMs);
  const itlValues = order.flatMap((request) => request.itl);
  const e2eValues = finished.map((request) => request.finishAt! - request.rec.arrivalMs);
  const observationStart = Math.min(...order.map((request) => request.rec.arrivalMs));
  const observationEnd = Math.max(
    now,
    ...finished.map((request) => request.finishAt!),
  );
  const observationMs = Math.max(1, observationEnd - observationStart);
  const emittedTokens = order.reduce((sum, request) => sum + request.emitted, 0);
  const outputTps = (emittedTokens * 1000) / observationMs;
  const memoryFeasible =
    order.filter((request) => request.kvBytes <= availableKv).length / order.length;
  const tail: TailRequest[] = order
    .map((request): TailRequest => ({
      id: request.rec.id,
      arrivalMs: request.rec.arrivalMs,
      queueMs: request.queueWaitMs,
      ttftMs: request.firstTokenAt === null ? 0 : request.firstTokenAt - request.rec.arrivalMs,
      itlMs:
        request.itl.length > 0
          ? request.itl.reduce((sum, value) => sum + value, 0) / request.itl.length
          : request.targetOutput > 1 && request.finishAt !== null && request.firstTokenAt !== null
            ? (request.finishAt - request.firstTokenAt) / (request.targetOutput - 1)
            : null,
      e2eMs:
        request.finishAt === null
          ? now - request.rec.arrivalMs
          : request.finishAt - request.rec.arrivalMs,
      outputTokens: request.rec.outputTokens,
      status:
        request.state === "done"
          ? "done"
          : request.state === "timeout"
            ? "timeout"
            : "unfinished",
    }))
    .sort((a, b) => b.e2eMs - a.e2eMs)
    .slice(0, 20);
  const unfinished = admitted - completed;
  if (timedOut > 0) warnings.push(`${timedOut} 条请求排队超时。`);
  if (unfinished > 0) warnings.push(`${unfinished} 条已接纳请求未完成。`);
  if (invalidMemory > 0) warnings.push(`${invalidMemory} 条请求单条 KV 超过可用显存。`);
  return {
    mode: plan.mode,
    requests: order.length,
    completed,
    unfinished,
    timedOut,
    rejected,
    ttft: percentile(ttftValues),
    itl: percentile(itlValues),
    e2e: percentile(e2eValues),
    outputTps,
    outputTpsPerCard: usedCards > 0 ? outputTps / usedCards : 0,
    usedCards,
    peakConcurrency,
    peakQueue,
    memoryFeasible,
    admitted,
    observationMs,
    synthetic: orderedRequests.some((request) => request.synthetic),
    events: timeline,
    tail,
    warnings,
  };
}
