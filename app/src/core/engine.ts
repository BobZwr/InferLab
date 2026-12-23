import type {
  Bound,
  Candidate,
  CandidatePlan,
  DeviceSpec,
  MemoryBreakdown,
  ModelSpec,
  OpCost,
  Parallel,
  Reason,
  RejectionSummary,
  ScanCoverage,
  ScanResult,
  Scene,
  Status,
  TopologySpec,
} from "../schema/types";
import { reason } from "../schema/types";
import { ErrorCodes, EstimatorError, asReason } from "../schema/errors";
import { hashObject } from "../schema/hash";
import { EFFICIENCIES, getDevice, getEfficiency, getModel, getTopology } from "../catalog";
import { compileModel, attentionKindAt } from "./ir/compile";
import { buildPlacement, worldSize, type Placement } from "./placement/ranks";
import { resolvePrecision, averageBytesPerElement } from "./ir/shapes";
import { buildStageOps, type StageOpsResult } from "./ir/ops";
import { estimateMemory } from "./schedule/memory";
import { v41KvBreakdown } from "./kv";
import { pipelineLatency, pipelineTime } from "./schedule/timeline";
import {
  phaseUtilization,
  workloadRatios,
  fp8EquivalentFlops,
  equivalentFlops,
  flopsBreakdown,
} from "./metrics";

export interface EstimateOptions {
  scene: Scene;
  deviceId: string;
  parallel?: Parallel;
  batchPerReplica?: number;
  replicas?: number;
  sceneHash?: string;
  deviceOverride?: DeviceSpec;
  topologyOverride?: TopologySpec;
}

export interface ScanGrid {
  tp?: number[];
  pp?: number[];
  dp?: number[];
  ep?: number[];
  pcp?: number[];
  dcp?: number[];
  batch?: number[];
}

export interface ScanOptions {
  maxCandidates?: number;
  batches?: number[];
  includeBaseline?: boolean;
  grid?: ScanGrid;
}

function makePlan(
  deviceId: string,
  topologyId: string,
  parallel: Parallel,
  batchPerReplica: number,
  replicas: number,
): CandidatePlan {
  const usedCards = worldSize(parallel) * Math.max(1, replicas);
  const id = hashObject({
    deviceId,
    topologyId,
    parallel,
    batchPerReplica,
    replicas,
  }).slice(0, 16);
  return {
    id,
    deviceId,
    topologyId,
    parallel,
    batchPerReplica,
    replicas: Math.max(1, replicas),
    usedCards,
  };
}

function statusForCode(code: string): Status {
  if (code === ErrorCodes.oom) return "OOM";
  if (
    code === ErrorCodes.epDivisibility ||
    code === ErrorCodes.dcpDivisibility ||
    code === ErrorCodes.headDivisibility ||
    code === ErrorCodes.worldOverflow ||
    code === ErrorCodes.prefixExceedsPrompt ||
    code === ErrorCodes.schemaInvalid
  ) {
    return "INVALID";
  }
  if (
    code === ErrorCodes.unknownModel ||
    code === ErrorCodes.unknownDevice ||
    code === ErrorCodes.unknownTopology ||
    code === ErrorCodes.unknownSpec
  ) {
    return "UNKNOWN";
  }
  if (
    code === ErrorCodes.unsupportedDtype ||
    code === ErrorCodes.unsupportedCrossDomain ||
    code === ErrorCodes.unsupportedTopology
  ) {
    return "UNSUPPORTED";
  }
  return "UNKNOWN";
}

function failedCandidate(
  plan: CandidatePlan,
  sceneHash: string,
  error: unknown,
): Candidate {
  const why = asReason(error);
  return {
    id: plan.id,
    sceneHash,
    deviceId: plan.deviceId,
    plan,
    cards: plan.usedCards,
    status: statusForCode(why.code),
    peakBytes: null,
    systemPeakBytes: null,
    peakBreakdown: null,
    ttftS: null,
    serviceTtftS: null,
    queueWaitS: null,
    tpotS: null,
    itlS: null,
    e2eS: null,
    promptTps: null,
    outputTps: null,
    qps: null,
    singleUserTps: null,
    stageTimesS: [],
    prefillBatchS: null,
    decodeBatchS: null,
    prefillMfu: null,
    prefillMbu: null,
    prefillMcu: null,
    prefillCbu: null,
    decodeMfu: null,
    decodeMbu: null,
    decodeMcu: null,
    decodeCbu: null,
    decodeComputeIntensity: null,
    decodeFlopsPerCapacity: null,
    decodeFlopsPerCapacityS: null,
    decodeBandwidthPerCapacity: null,
    decodeBandwidthPerCapacityS: null,
    decodeFlopsPerComm: null,
    decodeFp8EquivalentFlops: null,
    decodeInt8EquivalentFlops: null,
    decodeFlopsBreakdown: null,
    utilization: null,
    queueStable: false,
    bottleneck: null,
    opCosts: [],
    fusionSavings: [],
    reasons: [why],
    warnings: [],
  };
}

function maxOrZero(values: number[]): number {
  return values.length ? Math.max(...values) : 0;
}

function boundTotals(ops: OpCost[]): Record<Bound, number> {
  const totals: Record<Bound, number> = {
    compute: 0,
    hbm: 0,
    l2: 0,
    network: 0,
    host: 0,
    fixed: 0,
  };
  for (const op of ops) totals[op.bound] += op.durationS;
  return totals;
}

function dominantBound(totals: Record<Bound, number>): Bound | null {
  let best: Bound | null = null;
  let max = 0;
  for (const [bound, value] of Object.entries(totals) as Array<[Bound, number]>) {
    if (value > max) {
      max = value;
      best = bound;
    }
  }
  return max > 0 ? best : null;
}

/** Chain acceptance: E[tokens/step] = 1 + p + ... + p^k. */
export function expectedSpeculativeTokens(draftSteps: number, acceptance: number): number {
  const k = Math.max(0, Math.floor(draftSteps));
  const p = Math.min(1, Math.max(0, acceptance));
  if (k <= 0 || p <= 0) return 1;
  if (p >= 1) return k + 1;
  return (1 - Math.pow(p, k + 1)) / (1 - p);
}

export function speculativeTokensPerStep(scene: Scene, model: ModelSpec): number {
  if (scene.runtime.includeMtp === false) return 1;
  if ((model.mtpLayers ?? 0) <= 0 && !model.dspark) return 1;
  let k = Math.max(0, Math.floor(scene.runtime.draftSteps));
  if (model.dspark) k = Math.min(k, Math.max(1, model.dspark.blockSize));
  return expectedSpeculativeTokens(k, scene.runtime.draftAcceptance);
}

export function kvPerRequestBytes(
  placement: Placement,
  tokens: number,
  includeMtp = true,
  sparseKvInt8 = false,
): number {
  const model = placement.model;
  const p = placement.scene.parallel;
  const dq = model.headDim;
  const dv = model.headDim;
  const dim =
    model.attention === "MLA" && model.mla
      ? model.mla.kvLoraRank + model.mla.ropeDim
      : placement.localKvHeads * (dq + dv);
  const linearLayers = Array.from(
    { length: model.numLayers },
    (_, index) => attentionKindAt(model, index),
  ).filter((kind) => kind === "linear").length;
  const mtpLayers = includeMtp ? Math.max(0, model.mtpLayers ?? 0) : 0;
  const fullLayers = Math.max(0, model.numLayers - linearLayers) + mtpLayers;
  let kvBytes: number;
  if (model.architecture === "deepseek-v41") {
    kvBytes = v41KvBreakdown(
      model,
      placement.precision,
      tokens,
      1,
      includeMtp,
      sparseKvInt8,
      Math.max(1, p.dcp),
    ).totalBytes;
  } else {
    const kvOverride = model.kvBytesPerToken?.[placement.precision.kv.storage];
    kvBytes =
      kvOverride !== undefined
        ? (tokens * kvOverride) / Math.max(1, p.dcp)
        : (tokens * dim * averageBytesPerElement(placement.precision.kv.storage) * fullLayers) /
          Math.max(1, p.dcp);
  }
  const linearCfg = model.linearAttention;
  const localLinearKeyHeads = linearCfg ? Math.ceil(linearCfg.numKeyHeads / p.tp) : 0;
  const localLinearValueHeads = linearCfg ? Math.ceil(linearCfg.numValueHeads / p.tp) : 0;
  const localConvDim = linearCfg
    ? 2 * localLinearKeyHeads * linearCfg.keyHeadDim +
      localLinearValueHeads * linearCfg.valueHeadDim
    : 0;
  const stateBytes = linearCfg
    ? linearLayers * localLinearValueHeads * linearCfg.keyHeadDim * linearCfg.valueHeadDim * 4 +
      linearLayers * localConvDim * Math.max(0, linearCfg.convKernel - 1) * 2
    : 0;
  const pleStateBytes = model.ple
    ? model.ple.layerIds.length *
      Math.ceil(model.ple.keyWidth / Math.max(1, p.tp)) *
      Math.max(0, model.ple.convKernel - 1) *
      Math.max(1, model.ple.ngramSize ?? 1) *
      2
    : 0;
  return kvBytes + stateBytes + pleStateBytes;
}

export function estimateCandidate(options: EstimateOptions): Candidate {
  const scene = options.scene;
  const parallel = options.parallel ?? scene.parallel;
  const batch = options.batchPerReplica ?? scene.workload.batchPerReplica;
  const replicas = Math.max(1, options.replicas ?? 1);
  const topology = options.topologyOverride ?? getTopology(scene.topologyId);
  const plan = makePlan(
    options.deviceId,
    scene.topologyId,
    parallel,
    batch,
    replicas,
  );
  const sceneHash = options.sceneHash ?? hashObject(scene);

  try {
    if (!Number.isInteger(batch) || batch <= 0) {
      throw new EstimatorError(ErrorCodes.schemaInvalid, "workload.batchPerReplica", "批量必须为正整数");
    }
    const model = getModel(scene.modelId);
    if (!model) {
      throw new EstimatorError(ErrorCodes.unknownModel, "modelId", `未知模型 ${scene.modelId}`);
    }
    const device = options.deviceOverride ?? getDevice(options.deviceId);
    if (!device) {
      throw new EstimatorError(
        ErrorCodes.unknownDevice,
        "devices",
        `未知设备 ${options.deviceId}`,
      );
    }
    if (!topology) {
      throw new EstimatorError(
        ErrorCodes.unknownTopology,
        "topologyId",
        `未知拓扑 ${scene.topologyId}`,
      );
    }
    const precision = resolvePrecision(scene.precision, device);
    // Scan/sensitivity callers pass their grid point via options.parallel. The
    // placement and every downstream cost must see that parallel layout, not
    // the frozen scene baseline.
    const effectiveScene =
      parallel === scene.parallel ? scene : { ...scene, parallel };
    const placement = buildPlacement(effectiveScene, model, device, topology, precision);
    const compiled = compileModel(model);
    const efficiency =
      scene.mode === "theory" ? EFFICIENCIES["theory-v1"] : getEfficiency(scene.efficiencyId);
    const warnings: string[] = [];
    if (model.support === "synthetic") warnings.push("模型为合成资产，不可用于选型或采购决策。");
    if (device.support === "synthetic") warnings.push("设备为合成资产，不可用于选型或采购决策。");
    if (scene.mode === "expected" && (!scene.efficiencyId || efficiency.assumed)) {
      warnings.push(`使用${efficiency.assumed ? "假设" : ""}效率档 ${efficiency.id}；结果不是校准值。`);
    }
    warnings.push(...precision.notes, ...placement.notes, ...compiled.warnings);
    const requestedContext =
      scene.runtime.prefixTokens + scene.workload.prompt + scene.workload.output;
    if (model.maxContext && requestedContext > model.maxContext) {
      warnings.push(
        `请求上下文 ${requestedContext} 超过模型 max_position_embeddings=${model.maxContext}；结果按截断前负载计算。`,
      );
    }
    if (scene.runtime.firstToken === "D") {
      warnings.push("首 token 由 D 侧生成：交接和首个 D 步进入 TTFT。");
    }
    if (scene.runtime.draftSteps > 0) {
      if (scene.runtime.includeMtp === false) {
        warnings.push("includeMtp=false：投机草稿步数被忽略，decode 不生成 MTP/DSpark 算子与 MTP KV。");
      } else if ((model.mtpLayers ?? 0) <= 0 && !model.dspark) {
        warnings.push("模型没有 MTP/DSpark 草稿头：投机草稿步数被忽略。");
      } else {
        const k = Math.min(
          Math.max(0, Math.floor(scene.runtime.draftSteps)),
          model.dspark ? Math.max(1, model.dspark.blockSize) : Number.MAX_SAFE_INTEGER,
        );
        const e = expectedSpeculativeTokens(k, scene.runtime.draftAcceptance);
        warnings.push(
          `投机解码按链式接受 E=${e.toFixed(3)} tokens/step（k=${k}, p=${(scene.runtime.draftAcceptance * 100).toFixed(0)}%）；目标模型验证 k+1 个位置，草稿头按轮次缩放；未计树验证/回滚成本。`,
        );
      }
    }
    if (scene.runtime.sparseKvInt8 && model.architecture !== "deepseek-v41") {
      warnings.push("sparseKvInt8 仅对 DeepSeek V4.1 W8A8 生效；当前模型忽略该开关。");
    }
    if (scene.runtime.offloadTokens > 0) {
      warnings.push(
        `KV 卸载 ${scene.runtime.offloadTokens} tokens：容量按常驻扣除，decode 按 host ${(
          (placement.device.hostBw ?? 64e9) / 1e9
        ).toFixed(0)} GB/s 读取代理计。`,
      );
    }
    if (scene.runtime.prefixTokens > 0) {
      warnings.push("Prefix 命中按 HBM 读取近似；远端加载排队未接入。");
    }
    if (!scene.runtime.continuous) {
      warnings.push("连续批处理关闭；当前估算仍按批处理口径。");
    }
    if (model.window !== null) {
      warnings.push(`滑动窗口 ${model.window} 已用于有效注意力对数。`);
    }
    if (model.attention === "MLA" && model.architecture !== "deepseek-v41") {
      warnings.push("MLA 为吸收路径简化代理，需用真实 shape 夹具复核。");
    }

    const stages = placement.layersPerStage;
    const maxStage = stages.length - 1;
    const promptPerRank = Math.ceil(scene.workload.prompt / parallel.pcp);
    const microBatched = parallel.pp > 1;
    const opBatchP = microBatched ? 1 : batch;
    const opBatchD = microBatched ? 1 : batch;
    const opTokensP = opBatchP * promptPerRank;
    const opTokensD = opBatchD;
    const kvLenD = scene.runtime.prefixTokens + scene.workload.prompt + scene.workload.output - 1;
    const pResults: StageOpsResult[] = stages.map((layers, stage) =>
      buildStageOps({
        placement,
        compiled,
        efficiency,
        phase: "P",
        stage,
        stageLayers: layers,
        opBatch: opBatchP,
        opTokens: opTokensP,
        prompt: scene.workload.prompt,
        prefix: scene.runtime.prefixTokens,
        kvLen: scene.runtime.prefixTokens + scene.workload.prompt,
        firstToken: scene.runtime.firstToken,
        microBatched,
        maxStage,
      }),
    );
    const dResults: StageOpsResult[] = stages.map((layers, stage) =>
      buildStageOps({
        placement,
        compiled,
        efficiency,
        phase: "D",
        stage,
        stageLayers: layers,
        opBatch: opBatchD,
        opTokens: opTokensD,
        prompt: scene.workload.prompt,
        prefix: scene.runtime.prefixTokens,
        kvLen: Math.max(1, kvLenD),
        firstToken: scene.runtime.firstToken,
        microBatched,
        maxStage,
      }),
    );
    const stageTimesP = pResults.map((result) => result.stageS);
    const stageTimesD = dResults.map((result) => result.stageS);
    const prefillLatency = pipelineLatency(stageTimesP);
    const prefillPipelineS =
      parallel.pp > 1 ? pipelineTime(stageTimesP, batch) : prefillLatency;
    const decodeLatency = pipelineLatency(stageTimesD);
    const decodePipelineS =
      parallel.pp > 1 ? pipelineTime(stageTimesD, batch) : decodeLatency;
    const offloadedTokens = Math.min(
      Math.max(0, scene.runtime.offloadTokens),
      scene.runtime.prefixTokens + scene.workload.prompt + scene.workload.output,
    );
    const kvResidentTokens = scene.runtime.prefixTokens + scene.workload.prompt;
    const offloadS =
      offloadedTokens > 0 && kvResidentTokens > 0
        ? (kvPerRequestBytes(
            placement,
            kvResidentTokens,
            scene.runtime.includeMtp !== false,
            scene.runtime.sparseKvInt8 === true,
          ) *
            (offloadedTokens / Math.max(1, kvResidentTokens + scene.workload.output))) /
          Math.max(1, placement.device.hostBw ?? 64e9)
        : 0;
    const includeMtp = scene.runtime.includeMtp !== false;
    const hasDraftHead = (model.mtpLayers ?? 0) > 0 || Boolean(model.dspark);
    let draftK =
      includeMtp && hasDraftHead ? Math.max(0, Math.floor(scene.runtime.draftSteps)) : 0;
    if (model.dspark) draftK = Math.min(draftK, Math.max(1, model.dspark.blockSize));
    const specTokens =
      draftK > 0
        ? expectedSpeculativeTokens(draftK, scene.runtime.draftAcceptance)
        : 1;
    let decodeEffectiveS = decodeLatency + offloadS;
    // Latency is per request; the throughput pipeline covers the whole batch.
    let decodeEffectivePipelineS = decodePipelineS + offloadS * batch;
    if (draftK > 0) {
      const decodeOps = dResults.flatMap((result) => result.ops);
      const mainOps = decodeOps.filter((op) => op.layer < model.numLayers);
      const draftOps = decodeOps.filter((op) => op.layer >= model.numLayers);
      const verifyPositions = draftK + 1;
      const rounds = model.dspark
        ? Math.ceil(draftK / Math.max(1, model.dspark.blockSize))
        : draftK;
      const mainStepS = mainOps.reduce((sum, op) => {
        if (op.opClass === "comm") return sum + op.durationS * verifyPositions;
        let computeFactor = verifyPositions;
        if (op.opClass === "gemm") {
          const m = Math.max(1, Number(op.shape.M ?? op.shape.tokens ?? 1));
          const tileM = Math.max(1, Number(op.inputs.tileM ?? 128));
          computeFactor =
            Math.ceil((m * verifyPositions) / tileM) /
            Math.max(1, Math.ceil(m / tileM));
        }
        return (
          sum +
          op.fixedS +
          Math.max(op.computeS * computeFactor, op.hbmS, op.l2S)
        );
      }, 0);
      const draftStepS =
        draftOps.reduce((sum, op) => sum + op.durationS, 0) * rounds;
      const stepS = mainStepS + draftStepS;
      const scale = decodeLatency > 0 ? stepS / decodeLatency : 1;
      decodeEffectiveS = stepS + offloadS;
      decodeEffectivePipelineS = decodePipelineS * scale + offloadS * batch;
    }
    const promptTps = (batch * parallel.dp * scene.workload.prompt) / Math.max(1e-12, prefillPipelineS);
    const outputTps =
      (batch * parallel.dp * specTokens) / Math.max(1e-12, decodeEffectivePipelineS);
    const qps = outputTps / scene.workload.output;
    const tpotS = decodeEffectiveS / specTokens;
    const singleUserTps = tpotS > 0 ? 1 / tpotS : null;
    const netEff = scene.mode === "theory" ? 1 : efficiency.network;
    const handoffS =
      scene.runtime.firstToken === "D" && scene.pd.mode === "split"
        ? scene.pd.setupUs / 1e6 +
          kvPerRequestBytes(
            placement,
            scene.workload.prompt + scene.runtime.prefixTokens,
            scene.runtime.includeMtp !== false,
            scene.runtime.sparseKvInt8 === true,
          ) /
            Math.max(1, scene.pd.linkGBs * 1e9 * netEff)
        : 0;
    const serviceTtftS =
      prefillPipelineS + handoffS + (scene.runtime.firstToken === "D" ? decodeEffectiveS : 0);
    const lambda = scene.workload.arrivalRps;
    const mu = qps;
    let rho = 0;
    let queueStable = true;
    let queueWaitS: number | null = 0;
    if (!Number.isFinite(mu) || mu <= 0) {
      queueStable = false;
      queueWaitS = null;
    } else if (lambda === 0) {
      rho = 0;
      queueWaitS = 0;
    } else {
      rho = lambda / mu;
      if (rho >= 1) {
        queueStable = false;
        queueWaitS = null;
      } else {
        queueWaitS = Math.max(0, Math.log(rho / 0.01) / (mu - lambda));
      }
    }
    const ttftS = queueStable && queueWaitS !== null ? serviceTtftS + queueWaitS : null;
    const itlS = tpotS;
    const e2eS = ttftS !== null ? ttftS + Math.max(0, scene.workload.output - 1) * itlS : null;

    const commP = maxOrZero(pResults.map((result) => result.maxWire));
    const commD = maxOrZero(dResults.map((result) => result.maxWire));
    const residentP = Math.max(
      0,
      scene.runtime.prefixTokens +
        scene.workload.prompt -
        Math.min(scene.runtime.offloadTokens, scene.runtime.prefixTokens + scene.workload.prompt),
    );
    const residentD = Math.max(
      0,
      scene.runtime.prefixTokens +
        scene.workload.prompt +
        scene.workload.output -
        Math.min(
          scene.runtime.offloadTokens,
          scene.runtime.prefixTokens + scene.workload.prompt + scene.workload.output,
        ),
    );
    // Embedding lives on the first stage and LM head/final norm on the last.
    // Estimate every PP stage and keep the worst one instead of charging every
    // stage for both ends.
    const memoryFor = (
      targetPhase: "P" | "D",
      residentTokens: number,
      tokensForOps: number,
      commBytes: number,
    ): MemoryBreakdown => {
      let worst: MemoryBreakdown | null = null;
      stages.forEach((layers, stageIndex) => {
        const memory = estimateMemory({
          placement,
          phase: targetPhase,
          batch,
          residentTokens,
          tokensForOps,
          commBytes,
          expected: scene.mode === "expected",
          stageLayers: layers,
          stageIndex,
          stageCount: stages.length,
          includeMtp: scene.runtime.includeMtp !== false,
          sparseKvInt8: scene.runtime.sparseKvInt8 === true,
        });
        if (!worst || memory.totalBytes > worst.totalBytes) worst = memory;
      });
      return worst!;
    };
    const memoryP = memoryFor("P", residentP, opTokensP, commP);
    const memoryD = memoryFor("D", residentD, opTokensD, commD);
    const peakBreakdown: MemoryBreakdown =
      memoryP.totalBytes >= memoryD.totalBytes ? memoryP : memoryD;
    const allOps = [...pResults.flatMap((result) => result.ops), ...dResults.flatMap((result) => result.ops)];
    const allSavings = [
      ...pResults.flatMap((result) => result.savings),
      ...dResults.flatMap((result) => result.savings),
    ];
    const prefillUtil = phaseUtilization(allOps, device, "P");
    const decodeUtil = phaseUtilization(allOps, device, "D");
    const decodeOps = dResults.flatMap((result) => result.ops);
    const decodeRatios = workloadRatios(allOps, "D", peakBreakdown.totalBytes);
    const decodeFp8Eq = fp8EquivalentFlops(decodeOps);
    const decodeInt8Eq = equivalentFlops(decodeOps, "INT8");
    const decodeFlopsByComponent = flopsBreakdown(decodeOps, "D");
    const bottleneck = dominantBound(boundTotals(allOps));
    const reasons: Reason[] = [];
    let status: Status = "OK";
    if (peakBreakdown.residentBytes > device.memoryBytes) {
      status = "OOM";
      reasons.push(
        reason(
          ErrorCodes.oom,
          "memory.residentBytes",
          `常驻 ${peakBreakdown.residentBytes} B（权重+KV+线性状态）超过 ${device.memoryBytes} B，差额 ${peakBreakdown.residentBytes - device.memoryBytes} B`,
        ),
      );
    } else if (peakBreakdown.totalBytes > device.memoryBytes) {
      warnings.push(
        `常驻权重+KV ${peakBreakdown.residentBytes} B 在容量内；含运行缓冲峰值 ${peakBreakdown.totalBytes} B 超过 ${device.memoryBytes} B（保守估计，可能通过缓冲复用降低）。`,
      );
    }
    if (!queueStable) {
      if (status === "OK") status = "SLO_FAIL";
      reasons.push(
        reason(
          ErrorCodes.queueUnstable,
          "workload.arrivalRps",
          `ρ=${Number.isFinite(rho) ? rho.toFixed(3) : "∞"} ≥ 1，稳态 p99 不可定义`,
        ),
      );
    }
    if (status !== "OOM") {
      if (
        scene.slo.ttftP99Ms !== null &&
        ttftS !== null &&
        ttftS * 1000 > scene.slo.ttftP99Ms
      ) {
        status = "SLO_FAIL";
        reasons.push(
          reason(
            ErrorCodes.sloTtft,
            "slo.ttftP99Ms",
            `TTFT p99 ${(ttftS * 1000).toFixed(1)} ms > ${scene.slo.ttftP99Ms} ms`,
          ),
        );
      }
      if (
        scene.slo.itlP99Ms !== null &&
        itlS * 1000 > scene.slo.itlP99Ms
      ) {
        status = "SLO_FAIL";
        reasons.push(
          reason(
            ErrorCodes.sloItl,
            "slo.itlP99Ms",
            `ITL ${(itlS * 1000).toFixed(2)} ms > ${scene.slo.itlP99Ms} ms`,
          ),
        );
      }
      if (
        scene.slo.e2eP99Ms !== null &&
        e2eS !== null &&
        e2eS * 1000 > scene.slo.e2eP99Ms
      ) {
        status = "SLO_FAIL";
        reasons.push(
          reason(
            ErrorCodes.sloE2e,
            "slo.e2eP99Ms",
            `E2E p99 ${(e2eS * 1000).toFixed(1)} ms > ${scene.slo.e2eP99Ms} ms`,
          ),
        );
      }
    }

    return {
      id: plan.id,
      sceneHash,
      deviceId: device.id,
      plan,
      cards: plan.usedCards,
      status,
      peakBytes: peakBreakdown.totalBytes,
      systemPeakBytes: peakBreakdown.totalBytes * plan.usedCards,
      peakBreakdown,
      ttftS,
      serviceTtftS,
      queueWaitS,
      tpotS,
      itlS,
      e2eS,
      promptTps,
      outputTps,
      qps,
      singleUserTps,
      stageTimesS: stageTimesP,
      prefillBatchS: prefillPipelineS,
      decodeBatchS: decodePipelineS,
      prefillMfu: prefillUtil.mfu,
      prefillMbu: prefillUtil.mbu,
      prefillMcu: device.memoryBytes > 0 ? memoryP.residentBytes / device.memoryBytes : null,
      prefillCbu: prefillUtil.cbu,
      decodeMfu: decodeUtil.mfu,
      decodeMbu: decodeUtil.mbu,
      decodeMcu: device.memoryBytes > 0 ? memoryD.residentBytes / device.memoryBytes : null,
      decodeCbu: decodeUtil.cbu,
      decodeComputeIntensity: decodeRatios.computeIntensity,
      decodeFlopsPerCapacity: decodeRatios.flopsPerCapacity,
      decodeFlopsPerCapacityS:
        tpotS !== null && tpotS > 0 && decodeRatios.flopsPerCapacity !== null
          ? decodeRatios.flopsPerCapacity / tpotS
          : null,
      decodeBandwidthPerCapacity: decodeRatios.bandwidthPerCapacity,
      decodeBandwidthPerCapacityS:
        tpotS !== null && tpotS > 0 && decodeRatios.bandwidthPerCapacity !== null
          ? decodeRatios.bandwidthPerCapacity / tpotS
          : null,
      decodeFlopsPerComm: decodeRatios.flopsPerComm,
      decodeFp8EquivalentFlops: decodeFp8Eq,
      decodeInt8EquivalentFlops: decodeInt8Eq,
      decodeFlopsBreakdown: decodeFlopsByComponent,
      utilization: queueStable ? rho : null,
      queueStable,
      bottleneck,
      opCosts: allOps,
      fusionSavings: allSavings,
      reasons,
      warnings,
    };
  } catch (error) {
    return failedCandidate(plan, sceneHash, error);
  }
}

export interface TpotBatchOptions {
  scene: Scene;
  deviceId: string;
  targetTpotMs: number;
  parallel?: Parallel;
  maxBatch?: number;
  batches?: number[];
}

export interface TpotBatchResult {
  batch: number;
  candidate: Candidate;
  evaluated: number;
}

/**
 * Deterministic TPOT-constrained batch search: evaluate a power-of-two ladder
 * and return the largest batch whose TPOT is within the target.
 */
export function solveMaxBatchForTpot(options: TpotBatchOptions): TpotBatchResult | null {
  const targetS = options.targetTpotMs / 1000;
  if (!Number.isFinite(targetS) || targetS <= 0) return null;
  const maxBatch = Math.max(1, Math.floor(options.maxBatch ?? 256));
  const batches =
    options.batches ??
    (() => {
      const list: number[] = [];
      for (let batch = 1; batch <= maxBatch; batch *= 2) list.push(batch);
      if (!list.includes(maxBatch)) list.push(maxBatch);
      return list;
    })();
  let best: TpotBatchResult | null = null;
  let evaluated = 0;
  for (const batch of [...new Set(batches)].sort((a, b) => a - b)) {
    if (batch <= 0) continue;
    const candidate = estimateCandidate({
      scene: options.scene,
      deviceId: options.deviceId,
      parallel: options.parallel,
      batchPerReplica: batch,
    });
    evaluated++;
    if (
      candidate.status === "INVALID" ||
      candidate.status === "OOM" ||
      candidate.status === "UNSUPPORTED" ||
      candidate.status === "UNKNOWN" ||
      candidate.tpotS === null ||
      candidate.tpotS > targetS
    ) {
      continue;
    }
    if (!best || batch > best.batch) best = { batch, candidate, evaluated };
  }
  return best ? { ...best, evaluated } : null;
}

function divisors(value: number): number[] {
  const out: number[] = [];
  for (let i = 1; i <= value; i++) if (value % i === 0) out.push(i);
  return out;
}

function planKey(parallel: Parallel, batch: number): string {
  return `${parallel.tp}|${parallel.pp}|${parallel.dp}|${parallel.pcp}|${parallel.dcp}|${parallel.ep}|${batch}`;
}

function recordRejection(
  map: Map<string, RejectionSummary>,
  candidate: Candidate,
): void {
  const why = candidate.reasons[0];
  if (!why) return;
  const existing = map.get(why.code);
  if (existing) existing.count++;
  else
    map.set(why.code, {
      code: why.code,
      count: 1,
      examplePath: why.path,
      detail: why.detail,
    });
}

/**
 * Lazily yields scan candidates so the worker can stream partial results and
 * observe cancellation while the grid is still being evaluated. The generator
 * returns the final aggregate once exhausted.
 */
export function* scanCandidates(
  scene: Scene,
  options: ScanOptions = {},
): Generator<Candidate, ScanResult, void> {
  const maxCandidates = Math.max(1, options.maxCandidates ?? 240);
  const model = getModel(scene.modelId);
  const topology = getTopology(scene.topologyId);
  const rejected = new Map<string, RejectionSummary>();
  const sceneHash = hashObject(scene);
  if (!model || !topology) {
    const missing = !model
      ? reason(ErrorCodes.unknownModel, "modelId", `未知模型 ${scene.modelId}`)
      : reason(ErrorCodes.unknownTopology, "topologyId", `未知拓扑 ${scene.topologyId}`);
    rejected.set(missing.code, {
      code: missing.code,
      count: 1,
      examplePath: missing.path,
      detail: missing.detail,
    });
    const coverage: ScanCoverage = {
      considered: 0,
      attempted: 0,
      valid: 0,
      truncated: false,
      grid: "none",
    };
    return { candidates: [], rejected: [...rejected.values()], coverage };
  }
  const grid = options.grid ?? {};
  const tpList = (grid.tp ?? divisors(model.qHeads)).filter(
    (tp) => tp > 0 && tp <= Math.min(8, topology.cards),
  );
  const ppList = (grid.pp ?? [1, 2, 3, 4]).filter((pp) => pp > 0 && pp <= model.numLayers);
  const dpList = (grid.dp ?? [1, 2, 4]).filter((dp) => dp > 0);
  const epList =
    grid.ep ??
    (model.ffn === "moe"
      ? [1, 2, 4, 8, 16, 32, 64, 128].filter((ep) => ep <= model.experts)
      : [1]);
  const pcpList = (grid.pcp ?? [1]).filter((pcp) => pcp > 0);
  const dcpList = (grid.dcp ?? [1]).filter((dcp) => dcp > 0);
  const batchList = options.batches ?? grid.batch ?? [1, 2, 4, 8, 16];
  const deviceIds = [...new Set(scene.devices)];
  const combinations: Array<{ parallel: Parallel; batch: number }> = [];
  const seen = new Set<string>();
  const push = (parallel: Parallel, batch: number) => {
    const key = planKey(parallel, batch);
    if (seen.has(key)) return;
    if (worldSize(parallel) > topology.cards) return;
    if (model.qHeads % parallel.tp !== 0) return;
    if ((parallel.tp * parallel.dp) % parallel.ep !== 0) return;
    if (parallel.tp % parallel.dcp !== 0) return;
    seen.add(key);
    combinations.push({ parallel, batch });
  };
  if (options.includeBaseline !== false) {
    push(scene.parallel, scene.workload.batchPerReplica);
  }
  for (const tp of tpList) {
    for (const pp of ppList) {
      for (const dp of dpList) {
        for (const ep of epList) {
          if (ep > tp * dp) continue;
          for (const pcp of pcpList) {
            for (const dcp of dcpList) {
              for (const batch of batchList) {
                push({ tp, pp, dp, pcp, dcp, ep }, batch);
              }
            }
          }
        }
      }
    }
  }
  // Order by a mixture of card budgets instead of pure world-size ascending:
  // small worlds are Pareto-cheap, large worlds are where big MoE models
  // actually fit. Round-robin across world sizes keeps both represented when
  // the attempt budget truncates the grid.
  combinations.sort((a, b) => {
    return (
      b.parallel.ep - a.parallel.ep ||
      b.parallel.tp - a.parallel.tp ||
      a.parallel.pp - b.parallel.pp ||
      b.parallel.dp - a.parallel.dp ||
      a.batch - b.batch
    );
  });
  const baselineKey = planKey(scene.parallel, scene.workload.batchPerReplica);
  const baselineIndex = combinations.findIndex(
    (item) => planKey(item.parallel, item.batch) === baselineKey,
  );
  const baseline =
    baselineIndex >= 0 ? combinations.splice(baselineIndex, 1)[0] : undefined;
  const buckets = new Map<number, typeof combinations>();
  for (const combo of combinations) {
    const world = worldSize(combo.parallel);
    const list = buckets.get(world);
    if (list) list.push(combo);
    else buckets.set(world, [combo]);
  }
  const orderedCombinations: typeof combinations = [];
  if (baseline) orderedCombinations.push(baseline);
  const worlds = [...buckets.keys()].sort((a, b) => a - b);
  for (let round = 0; ; round++) {
    let added = false;
    for (const world of worlds) {
      const list = buckets.get(world)!;
      if (round < list.length) {
        orderedCombinations.push(list[round]);
        added = true;
      }
    }
    if (!added) break;
  }
  const candidates: Candidate[] = [];
  let attempted = 0;
  outer: for (const combo of orderedCombinations) {
    for (const deviceId of deviceIds) {
      if (attempted >= maxCandidates) break outer;
      attempted++;
      const candidate = estimateCandidate({
        scene,
        deviceId,
        parallel: combo.parallel,
        batchPerReplica: combo.batch,
        sceneHash,
      });
      if (
        candidate.status === "INVALID" ||
        candidate.status === "UNSUPPORTED" ||
        candidate.status === "UNKNOWN"
      ) {
        recordRejection(rejected, candidate);
      } else {
        candidates.push(candidate);
        yield candidate;
      }
    }
  }
  const coverage: ScanCoverage = {
    considered: orderedCombinations.length * deviceIds.length,
    attempted,
    valid: candidates.length,
    truncated: attempted < orderedCombinations.length * deviceIds.length,
    grid: `TP[${tpList.join(",")}] PP[${ppList.join(",")}] DP[${dpList.join(",")}] PCP[${pcpList.join(",")}] DCP[${dcpList.join(",")}] EP[${epList.join(",")}] batch[${batchList.join(",")}]`,
  };
  return { candidates, rejected: [...rejected.values()], coverage };
}

export function scanScene(scene: Scene, options: ScanOptions = {}): ScanResult {
  const iterator = scanCandidates(scene, options);
  let step = iterator.next();
  while (!step.done) step = iterator.next();
  return step.value;
}
