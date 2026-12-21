import type { MemoryBreakdown, MemoryTensor, ModelSpec, Phase, PleSpec } from "../../schema/types";
import { averageBytesPerElement, storageBytes } from "../ir/shapes";
import { attentionKindAt, layerKindAt } from "../ir/compile";
import type { Placement } from "../placement/ranks";

export interface MemoryInput {
  placement: Placement;
  phase: Phase;
  batch: number;
  residentTokens: number;
  tokensForOps: number;
  commBytes: number;
  expected: boolean;
  stageLayers: number[];
  /** Global PP stage index; omit for a single-stage (legacy) estimate. */
  stageIndex?: number;
  /** Number of PP stages; omit for a single-stage (legacy) estimate. */
  stageCount?: number;
}

interface Interval {
  id: string;
  kind: string;
  bytes: number;
  born: number;
  lastUse: number;
}

function isPrime(value: number): boolean {
  if (value < 2) return false;
  if (value % 2 === 0) return value === 2;
  for (let divisor = 3; divisor * divisor <= value; divisor += 2) {
    if (value % divisor === 0) return false;
  }
  return true;
}

function nthPrimeAfter(start: number, count: number): number {
  let prime = start;
  for (let found = 0; found < count; found++) {
    prime += 1;
    while (!isPrime(prime)) prime += 1;
  }
  return prime;
}

const ngramRowCache = new Map<string, number>();

function pleNgramRows(ple: PleSpec): number {
  if (ple.ngramRows && ple.ngramRows > 0) return ple.ngramRows;
  if (ple.ngramHeads <= 0 || ple.ngramVocabBase <= 0) return 0;
  const key = `${ple.ngramHeads}:${ple.ngramVocabBase}:${ple.ngramVocabDivisibleBy}`;
  const cached = ngramRowCache.get(key);
  if (cached !== undefined) return cached;
  let total = 0;
  for (let head = 1; head <= ple.ngramHeads; head++) {
    total += nthPrimeAfter(ple.ngramVocabBase - 1, head);
  }
  const divisor = Math.max(1, ple.ngramVocabDivisibleBy);
  const padded = Math.ceil(total / divisor) * divisor;
  ngramRowCache.set(key, padded);
  return padded;
}

/** Exact Qwen3.5/Qwen4 ViT + PatchMerger parameter bytes (BF16). */
function visionWeightBytes(model: ModelSpec): number {
  const vision = model.vision;
  if (!vision || vision.layers <= 0 || vision.hidden <= 0) return 0;
  const vd = vision.hidden;
  const vi = vision.intermediate;
  const patch = Math.max(1, vision.patchSize);
  const temporal = Math.max(1, vision.temporalPatchSize ?? 2);
  const channels = Math.max(1, vision.inChannels ?? 3);
  const positions = Math.max(0, vision.numPositionEmbeddings ?? 2304);
  const merge = Math.max(1, vision.downsampleRatio ?? 2);
  const patchEmbed = vd * channels * temporal * patch * patch + vd;
  const posEmbed = positions * vd;
  const block =
    vd * 3 * vd +
    3 * vd +
    vd * vd +
    vd +
    vd * vi +
    vi +
    vi * vd +
    vd +
    4 * vd;
  const mergeDim = vd * merge * merge;
  const merger = 2 * vd + mergeDim * mergeDim + mergeDim + mergeDim * model.hidden + model.hidden;
  return (patchEmbed + posEmbed + vision.layers * block + merger) * 2;
}

function hyperLayerElements(model: ModelSpec, tp: number): number {
  const hc = model.hyperConnection;
  if (!hc || hc.count <= 0) return 0;
  const hcHidden = hc.count * model.hidden;
  const perConnection =
    hcHidden +
    Math.ceil((2 * hc.lowrank * hcHidden) / Math.max(1, tp)) +
    Math.ceil((hc.count * hcHidden) / Math.max(1, tp));
  return 2 * perConnection;
}

function hyperMixerElements(model: ModelSpec, tp: number): number {
  const hc = model.hyperConnection;
  if (!hc || hc.count <= 0) return 0;
  const hcHidden = hc.count * model.hidden;
  return hcHidden + Math.ceil((2 * hc.lowrank * hcHidden) / Math.max(1, tp));
}

function pleLayerElements(model: ModelSpec, tp: number): number {
  const ple = model.ple;
  if (!ple || ple.layerIds.length === 0) return 0;
  const keyWidth = Math.ceil(ple.keyWidth / Math.max(1, tp));
  const valueWidth = Math.ceil(ple.valueWidth / Math.max(1, tp));
  const ngram = ple.hostOffload
    ? 0
    : Math.ceil((pleNgramRows(ple) * ple.ngramDim) / Math.max(1, tp));
  return (
    keyWidth * model.hidden +
    valueWidth * model.hidden +
    keyWidth * Math.max(1, ple.convKernel) +
    3 * ple.keyWidth +
    ngram
  );
}

function hostPleElements(model: ModelSpec): number {
  const ple = model.ple;
  if (!ple?.hostOffload) return 0;
  return pleNgramRows(ple) * Math.max(0, ple.ngramDim);
}

function indexerElements(model: ModelSpec, tp: number): number {
  const sparse = model.sparseAttention;
  if (!sparse || sparse.indexerHeads <= 0 || sparse.indexerKvHeads === undefined) return 0;
  const width = (sparse.indexerHeads + sparse.indexerKvHeads) * sparse.indexerHeadDim;
  return model.hidden * Math.ceil(width / Math.max(1, tp)) + 2 * sparse.indexerHeadDim;
}

function ledgerFor(placement: Placement) {
  const model = placement.model;
  const precision = placement.precision;
  const actual = {
    w: precision.weight.storage,
    a: precision.activation.storage,
    q: precision.q.storage,
    kv: precision.kv.storage,
    linear: precision.linear.storage,
    expert: precision.expert.storage,
  };
  const option = model.precisionOptions?.find(
    (item) =>
      item.precision.w === actual.w &&
      item.precision.a === actual.a &&
      item.precision.q === actual.q &&
      item.precision.kv === actual.kv &&
      item.precision.linear === actual.linear &&
      item.precision.expert === actual.expert,
  );
  return option ? model.weightLedgers?.[option.id] : undefined;
}

export function estimateMemory(input: MemoryInput): MemoryBreakdown {
  const { placement, phase } = input;
  const { model, precision } = placement;
  const p = placement.scene.parallel;
  const stageIndex = input.stageIndex ?? 0;
  const stageCount = input.stageCount ?? 1;
  const isFirstStage = stageIndex === 0;
  const isLastStage = stageIndex === stageCount - 1;
  const weightBytes = precision.weight.storage;
  const qStorage = precision.q.storage;
  const linearStorage = precision.linear.storage;
  const expertStorage = precision.expert.storage;
  const kvStorage = precision.kv.storage;
  const actStorage = precision.activation.storage;
  const localVocab = Math.ceil(model.vocab / p.tp);
  const localQ = model.qHeads / p.tp;
  const localKv = placement.localKvHeads;
  const localI = Math.ceil(model.intermediate / p.tp);
  const sharedI = Math.ceil((model.sharedIntermediate ?? model.moeIntermediate) / p.tp);
  const dq = model.headDim;
  const dv = model.headDim;
  const mla = model.mla;
  const linearCfg = model.linearAttention;
  const localLinearKeyHeads = linearCfg ? Math.ceil(linearCfg.numKeyHeads / p.tp) : 0;
  const localLinearValueHeads = linearCfg ? Math.ceil(linearCfg.numValueHeads / p.tp) : 0;
  const linearQkvWidth = linearCfg
    ? 2 * localLinearKeyHeads * linearCfg.keyHeadDim +
      localLinearValueHeads * linearCfg.valueHeadDim
    : 0;
  const linearOutDim = localLinearValueHeads * (linearCfg?.valueHeadDim ?? 0);
  const fullLayerCount = input.stageLayers.filter(
    (layer) => attentionKindAt(model, layer) !== "linear",
  ).length;
  const linearLayerCount = input.stageLayers.length - fullLayerCount;

  let weightElements = isFirstStage ? localVocab * model.hidden : 0;
  let qWeightElements = 0;
  let linearWeightElements = 0;
  let expertWeightElements = 0;
  if (!model.tieEmbedding && isLastStage) weightElements += localVocab * model.hidden;

  const addFullAttentionWeights = () => {
    qWeightElements += model.hidden * (model.qGate ? 2 : 1) * localQ * dq;
    weightElements += model.hidden * 2 * localKv * dq + localQ * dq * model.hidden;
    if (model.qkNorm) weightElements += 2 * dq;
    weightElements += indexerElements(model, p.tp);
  };
  const addMlaAttentionWeights = () => {
    if (!mla) return;
    qWeightElements += model.hidden * mla.qLoraRank + mla.qLoraRank * localQ * dq;
    weightElements += model.hidden * (mla.kvLoraRank + mla.ropeDim) + localQ * dq * model.hidden;
  };
  const addLinearAttentionWeights = () => {
    if (!linearCfg) return;
    const localKeyDim = localLinearKeyHeads * linearCfg.keyHeadDim;
    const localValueDim = localLinearValueHeads * linearCfg.valueHeadDim;
    const qkvWidth = 2 * localKeyDim + localValueDim;
    const zWidth = localValueDim;
    const aWidth = localLinearValueHeads;
    const convKernel = Math.max(1, linearCfg.convKernel);
    linearWeightElements +=
      model.hidden * (qkvWidth + zWidth + 2 * aWidth) +
      qkvWidth * convKernel +
      2 * aWidth +
      localValueDim * model.hidden;
    // RMSNormGated is shared per head on head_v_dim and replicated across TP.
    weightElements += linearCfg.valueHeadDim;
  };
  const addMlpWeights = (kind: "dense" | "moe") => {
    if (kind === "moe" && model.ffn === "moe") {
      weightElements += model.hidden * model.experts;
      if (model.sharedExperts > 0) {
        weightElements += model.hidden;
        weightElements += 3 * model.hidden * sharedI * model.sharedExperts;
      }
      expertWeightElements += placement.maxLocalExperts * 3 * model.hidden * model.moeIntermediate;
    } else {
      weightElements += 3 * model.hidden * localI;
    }
  };

  const hasHyper = Boolean(model.hyperConnection);
  for (const layerIndex of input.stageLayers) {
    const kind = layerKindAt(model, layerIndex);
    if (hasHyper) weightElements += hyperLayerElements(model, p.tp);
    else weightElements += 2 * model.hidden;
    if (model.engram) {
      const engramIndex = model.engram.layerIds.indexOf(layerIndex);
      if (engramIndex >= 0) {
        const rows = model.engram.numEmbeddings[engramIndex] ?? 0;
        weightElements += (rows * model.engram.headDim) / Math.max(1, p.ep);
      }
    }
    if (model.ple?.layerIds.includes(layerIndex)) {
      weightElements += pleLayerElements(model, p.tp);
    }
    if (attentionKindAt(model, layerIndex) === "linear" && linearCfg) {
      addLinearAttentionWeights();
    } else if (model.attention === "MLA" && mla) {
      addMlaAttentionWeights();
    } else {
      addFullAttentionWeights();
    }
    addMlpWeights(kind);
  }
  if (isLastStage) {
    if (hasHyper) weightElements += hyperMixerElements(model, p.tp);
    else weightElements += model.hidden;
    const mtpCount = Math.max(0, model.mtpLayers ?? 0);
    const hc = model.hyperConnection;
    for (let mtp = 0; mtp < mtpCount; mtp++) {
      if (hasHyper && hc) {
        weightElements += 2 * model.hidden * model.hidden;
        weightElements += model.hidden + hc.count * model.hidden;
        weightElements += hyperMixerElements(model, p.tp);
        weightElements += hyperLayerElements(model, p.tp);
      } else {
        weightElements += 2 * model.hidden * model.hidden + 3 * model.hidden;
        weightElements += 2 * model.hidden;
      }
      if (model.attention === "MLA" && mla) addMlaAttentionWeights();
      else addFullAttentionWeights();
      addMlpWeights(model.ffn === "moe" ? "moe" : "dense");
    }
  }

  const kvDivisor = Math.max(1, p.dcp * (phase === "P" ? p.pcp : 1));
  const kvDim =
    model.attention === "MLA" && mla ? mla.kvLoraRank + mla.ropeDim : localKv * (dq + dv);
  const mtpKvLayers = isLastStage ? Math.max(0, model.mtpLayers ?? 0) : 0;
  const kvElements =
    (input.batch * input.residentTokens * (fullLayerCount + mtpKvLayers) * kvDim) / kvDivisor;
  const linearStateElements =
    input.batch *
    linearLayerCount *
    localLinearValueHeads *
    (linearCfg?.keyHeadDim ?? 0) *
    (linearCfg?.valueHeadDim ?? 0);

  const genericWeightBytesTotal =
    storageBytes(weightElements, weightBytes) +
    storageBytes(qWeightElements, qStorage) +
    storageBytes(linearWeightElements, linearStorage) +
    storageBytes(expertWeightElements, expertStorage);
  const ledger = stageCount === 1 ? ledgerFor(placement) : undefined;
  const visionBytes = !ledger && isFirstStage ? visionWeightBytes(model) : 0;
  const kvFactor = Math.max(1, Math.min(p.tp, Math.max(1, model.kvHeads)));
  const weightBytesTotal = ledger
    ? ledger.replicatedBytes +
      Math.ceil(ledger.tpShardedBytes / Math.max(1, p.tp)) +
      Math.ceil((ledger.kvShardedBytes ?? 0) / kvFactor) +
      Math.ceil(ledger.distributedBytes / Math.max(1, p.ep))
    : genericWeightBytesTotal + visionBytes;
  const hostWeightBytes = ledger
    ? (ledger.hostBytes ?? 0)
    : storageBytes(hostPleElements(model), weightBytes);
  const kvOverride = model.kvBytesPerToken?.[kvStorage];
  const kvBytesTotal =
    kvOverride !== undefined
      ? (input.batch * input.residentTokens * kvOverride) / kvDivisor
      : storageBytes(kvElements, kvStorage);
  const linearStateBytesTotal = linearStateElements * 4;
  const tokens = Math.max(0, input.tokensForOps);
  const actBytesPerElement = averageBytesPerElement(actStorage);
  const tensors: Interval[] = [];
  const end = 10_000;

  tensors.push({ id: "weights", kind: "weights", bytes: weightBytesTotal, born: 0, lastUse: end });
  tensors.push({ id: "kv", kind: "kv", bytes: kvBytesTotal, born: 0, lastUse: end });
  if (linearStateBytesTotal > 0) {
    tensors.push({ id: "linear_state", kind: "linear", bytes: linearStateBytesTotal, born: 0, lastUse: end });
  }

  let cursor = 1;
  const fullQkv =
    model.attention === "MLA" && mla
      ? Math.max(mla.kvLoraRank + mla.ropeDim, localQ * dq)
      : (model.qGate ? 2 : 1) * localQ * dq + 2 * localKv * dq;

  for (let i = 0; i < input.stageLayers.length; i++) {
    const kind = layerKindAt(model, input.stageLayers[i]);
    const add = (name: string, elements: number, lifetime = 2) => {
      const bytes = elements * actBytesPerElement;
      tensors.push({
        id: `L${input.stageLayers[i]}.${name}`,
        kind: "active",
        bytes,
        born: cursor,
        lastUse: cursor + lifetime,
      });
      cursor += 1;
    };
    add("hidden", tokens * model.hidden, 3);
    add("norm1", tokens * model.hidden);
    const linearLayer = attentionKindAt(model, input.stageLayers[i]) === "linear" && linearCfg;
    add("qkv", tokens * (linearLayer ? linearQkvWidth : fullQkv), 3);
    add("attention", tokens * (linearLayer ? linearOutDim : localQ * dv), 2);
    add("o", tokens * model.hidden, 2);
    add("res1", tokens * model.hidden, 2);
    add("norm2", tokens * model.hidden);
    const ffnWidth =
      kind === "moe" && model.ffn === "moe"
        ? Math.max(sharedI * 2, model.moeIntermediate * Math.min(model.topK, model.experts))
        : localI * 2;
    if (kind === "moe" && model.ffn === "moe") {
      add("router", tokens * model.experts);
      add("dispatch", tokens * model.hidden, 3);
      add("experts", tokens * Math.min(model.topK, model.experts) * model.moeIntermediate, 3);
      add("combine", tokens * model.hidden, 2);
      if (model.sharedExperts > 0) add("shared", tokens * ffnWidth, 2);
    } else {
      add("ffn", tokens * ffnWidth, 3);
      add("down", tokens * model.hidden, 2);
    }
    add("res2", tokens * model.hidden, 2);
  }
  cursor += 1;
  if (isLastStage) {
    tensors.push({ id: "final_norm", kind: "active", bytes: tokens * model.hidden * actBytesPerElement, born: cursor, lastUse: cursor + 2 });
  }
  cursor += 2;
  const activeEvents = tensors
    .filter((tensor) => tensor.kind === "active")
    .flatMap((tensor) => [
      { at: tensor.born, delta: tensor.bytes },
      { at: tensor.lastUse, delta: -tensor.bytes },
    ])
    .sort((a, b) => a.at - b.at || a.delta - b.delta);
  let activeNow = 0;
  let activePeak = 0;
  for (const event of activeEvents) {
    activeNow += event.delta;
    activePeak = Math.max(activePeak, activeNow);
  }
  const workspaceBytes = input.expected ? Math.max(2 ** 20, activePeak * 0.05) : 0;
  if (workspaceBytes > 0) {
    tensors.push({ id: "workspace", kind: "workspace", bytes: workspaceBytes, born: 1, lastUse: cursor + 4 });
  }
  const commBytes = input.commBytes;
  if (commBytes > 0) {
    tensors.push({ id: "comm", kind: "comm", bytes: commBytes, born: 1, lastUse: cursor + 4 });
  }
  const reserveBytes = input.expected ? weightBytesTotal * 0.03 : 0;
  if (reserveBytes > 0) {
    tensors.push({ id: "reserve", kind: "reserve", bytes: reserveBytes, born: 0, lastUse: end });
  }

  const events: Array<{ time: number; delta: number; kind: string; id: string }> = [];
  for (const tensor of tensors) {
    events.push({ time: tensor.born, delta: tensor.bytes, kind: tensor.kind, id: tensor.id });
    events.push({ time: tensor.lastUse, delta: -tensor.bytes, kind: tensor.kind, id: tensor.id });
  }
  events.sort((a, b) => a.time - b.time || a.delta - b.delta);
  const live = new Map<string, number>();
  let total = 0;
  let peak = 0;
  let peakTime = 0;
  let peakKinds = new Map<string, number>();
  let index = 0;
  while (index < events.length) {
    const time = events[index].time;
    const group: typeof events = [];
    while (index < events.length && events[index].time === time) {
      group.push(events[index]);
      index++;
    }
    for (const event of group.filter((e) => e.delta < 0)) {
      total += event.delta;
      live.set(event.kind, (live.get(event.kind) ?? 0) + event.delta);
    }
    for (const event of group.filter((e) => e.delta > 0)) {
      total += event.delta;
      live.set(event.kind, (live.get(event.kind) ?? 0) + event.delta);
    }
    if (total > peak) {
      peak = total;
      peakTime = time;
      peakKinds = new Map(live);
    }
  }
  const kindBytes = (kind: string) => Math.max(0, peakKinds.get(kind) ?? 0);
  return {
    totalBytes: peak,
    residentBytes: weightBytesTotal + kvBytesTotal + linearStateBytesTotal,
    capacityBytes: placement.device.memoryBytes,
    weightsBytes: kindBytes("weights"),
    hostWeightBytes,
    kvBytes: kindBytes("kv"),
    linearStateBytes: kindBytes("linear"),
    activeBytes: kindBytes("active"),
    workspaceBytes: kindBytes("workspace"),
    commBytes: kindBytes("comm"),
    reserveBytes: kindBytes("reserve"),
    peakPhase: phase,
    peakTimeS: peakTime,
    tensors: tensors.map<MemoryTensor>((t) => ({
      id: t.id,
      kind: t.kind,
      bytes: t.bytes,
      born: t.born,
      lastUse: t.lastUse,
      rank: placement.scene.parallel.tp > 0 ? 0 : 0,
    })),
  };
}
