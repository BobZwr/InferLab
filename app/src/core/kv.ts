import type { ModelSpec } from "../schema/types";
import type { ResolvedPrecision } from "./ir/shapes";

export interface V41KvSlots {
  winSlotB: number;
  compSlotB: number;
  idxSlotB: number;
  persistentPerToken: number;
}

export interface V41KvBreakdown {
  persistentBytes: number;
  windowBytes: number;
  draftWindowBytes: number;
  hashStateBytes: number;
  totalBytes: number;
  persistentPerToken: number;
  winSlotB: number;
  compSlotB: number;
  idxSlotB: number;
}

function ceilDiv(a: number, b: number): number {
  return Math.max(0, Math.ceil(a / Math.max(1, b)));
}

/**
 * DeepSeek V4.1 KV slot widths.
 * - Native FP8/FP4 layout: 528 B window, 288 B compressed latent, 68 B index -> 890 B/token.
 * - BF16/A3 runtime layout: 1024 B window, 1024 B compressed, 130 B index -> 2885 B/token.
 * - Sparse-KV INT8 (BF16 layout only): compressed 512 B INT8 + 16x2 B FP16 scales = 576 B -> 1765 B/token.
 */
export function v41KvSlots(
  model: ModelSpec,
  precision: ResolvedPrecision,
  sparseKvInt8: boolean,
): V41KvSlots {
  const headDim = Math.max(1, model.headDim);
  const indexHeadDim = Math.max(1, model.sparseAttention?.indexerHeadDim ?? 128);
  const kvStorage = precision.kv.storage;
  const nativeLayout =
    kvStorage === "FP4" ||
    kvStorage === "MXFP4" ||
    kvStorage === "FP8" ||
    kvStorage === "MXFP8";
  if (!nativeLayout) {
    const sparseActive = sparseKvInt8 && precision.weight.storage === "INT8";
    const winSlotB = headDim * 2;
    const compSlotB = sparseActive
      ? headDim + ceilDiv(headDim, 16) * 2
      : headDim * 2;
    const idxSlotB = indexHeadDim + 2;
    const ratios = model.sparseAttention?.compressRatios ?? [];
    let persistentPerToken = 0;
    for (const src of model.kvSourceLayers ?? []) {
      const ratio = ratios[src] ?? 0;
      if (ratio > 0) persistentPerToken += (compSlotB + idxSlotB) / ratio;
    }
    return { winSlotB, compSlotB, idxSlotB, persistentPerToken };
  }
  const winSlotB = headDim + ceilDiv(headDim, 32);
  const compSlotB = headDim * 0.5 + ceilDiv(headDim, 16);
  const idxSlotB = indexHeadDim * 0.5 + ceilDiv(indexHeadDim, 32);
  const ratios = model.sparseAttention?.compressRatios ?? [];
  let persistentPerToken = 0;
  for (const src of model.kvSourceLayers ?? []) {
    const ratio = ratios[src] ?? 0;
    if (ratio > 0) persistentPerToken += (compSlotB + idxSlotB) / ratio;
  }
  return { winSlotB, compSlotB, idxSlotB, persistentPerToken };
}

/**
 * Per-rank V4.1 KV capacity split into persistent, bounded window rings,
 * DSpark draft windows and Engram int64 hash state.
 */
export function v41KvBreakdown(
  model: ModelSpec,
  precision: ResolvedPrecision,
  seqLen: number,
  batch: number,
  includeMtp: boolean,
  sparseKvInt8: boolean,
  divisor = 1,
): V41KvBreakdown {
  const slots = v41KvSlots(model, precision, sparseKvInt8);
  const S = Math.max(1, seqLen);
  const B = Math.max(0, batch);
  const div = Math.max(1, divisor);
  const win = Math.max(1, model.window ?? 128);
  const winSlots = Math.min(win, S);
  const persistentBytes = Math.ceil((slots.persistentPerToken * S * B) / div);
  const windowBytes = Math.ceil((model.numLayers * winSlots * slots.winSlotB * B) / div);
  const mtpLayers = includeMtp ? Math.max(0, model.mtpLayers ?? 0) : 0;
  const draftWindowBytes = Math.ceil((mtpLayers * winSlots * slots.winSlotB * B) / div);
  const hashStateBytes =
    model.engram && model.engram.layerIds.length > 0
      ? Math.ceil((8 * S * B) / div)
      : 0;
  return {
    persistentBytes,
    windowBytes,
    draftWindowBytes,
    hashStateBytes,
    totalBytes: persistentBytes + windowBytes + draftWindowBytes + hashStateBytes,
    persistentPerToken: slots.persistentPerToken,
    winSlotB: slots.winSlotB,
    compSlotB: slots.compSlotB,
    idxSlotB: slots.idxSlotB,
  };
}
