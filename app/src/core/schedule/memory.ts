import type { MemoryBreakdown, MemoryTensor, Phase } from "../../schema/types";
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
  for (const layerIndex of input.stageLayers) {
    const kind = layerKindAt(model, layerIndex);
    weightElements += 2 * model.hidden;
    if (attentionKindAt(model, layerIndex) === "linear" && linearCfg) {
      linearWeightElements += model.hidden * linearQkvWidth + linearOutDim * model.hidden;
    } else if (model.attention === "MLA" && mla) {
      qWeightElements += model.hidden * mla.qLoraRank + mla.qLoraRank * localQ * dq;
      weightElements +=
        model.hidden * (mla.kvLoraRank + mla.ropeDim) + localQ * dq * model.hidden;
    } else {
      qWeightElements += model.hidden * (model.qGate ? 2 : 1) * localQ * dq;
      weightElements +=
        model.hidden * 2 * localKv * dq + localQ * dq * model.hidden;
    }
    if (kind === "moe" && model.ffn === "moe") {
      weightElements += model.hidden * model.experts;
      expertWeightElements += placement.maxLocalExperts * 3 * model.hidden * model.moeIntermediate;
      if (model.sharedExperts > 0) {
        weightElements += 3 * model.hidden * sharedI * model.sharedExperts;
      }
    } else {
      weightElements += 3 * model.hidden * localI;
    }
  }
  if (isLastStage) weightElements += model.hidden;

  const kvDivisor = Math.max(1, p.dcp * (phase === "P" ? p.pcp : 1));
  const kvDim =
    model.attention === "MLA" && mla ? mla.kvLoraRank + mla.ropeDim : localKv * (dq + dv);
  const kvElements =
    (input.batch * input.residentTokens * fullLayerCount * kvDim) / kvDivisor;
  const linearStateElements =
    input.batch *
    linearLayerCount *
    localLinearValueHeads *
    (linearCfg?.keyHeadDim ?? 0) *
    (linearCfg?.valueHeadDim ?? 0);

  const weightBytesTotal =
    storageBytes(weightElements, weightBytes) +
    storageBytes(qWeightElements, qStorage) +
    storageBytes(linearWeightElements, linearStorage) +
    storageBytes(expertWeightElements, expertStorage);
  const kvBytesTotal = storageBytes(kvElements, kvStorage);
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
    capacityBytes: placement.device.memoryBytes,
    weightsBytes: kindBytes("weights"),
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
