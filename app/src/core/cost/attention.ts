import type { OpCost } from "../../schema/types";
import { peakFor, storageBytes } from "../ir/shapes";
import { type CostContext, effectiveRates, finishOp } from "./common";

export interface AttentionParams {
  id: string;
  A: number;
  Lq: number;
  Lkv: number;
  Hq: number;
  Hkv: number;
  dq: number;
  dv: number;
  batch: number;
  mlaDkv?: number;
  kind?: string;
  sourceIds?: string[];
  calls?: number;
}

export function attentionCost(ctx: CostContext, params: AttentionParams): OpCost {
  const { device, precision } = ctx;
  const rates = effectiveRates(ctx);
  const batch = Math.max(1, params.batch);
  const isMla = params.mlaDkv !== undefined;
  const dkv = isMla ? Math.max(1, params.mlaDkv ?? 1) : params.dq;
  const kvDim = isMla ? dkv : params.dq + params.dv;
  const kvHeads = isMla ? 1 : Math.max(1, params.Hkv);
  const actStorage = precision.activation.storage;
  const kvStorage = precision.kv.storage;
  const qBytes = storageBytes(params.Lq * params.Hq * params.dq, actStorage);
  const kvUnique = storageBytes(params.Lkv * kvHeads * kvDim, kvStorage);
  const outBytes = storageBytes(params.Lq * params.Hq * params.dv, actStorage);
  const lqPerRequest = Math.max(1, params.Lq / batch);
  const lkvPerRequest = Math.max(1, params.Lkv / batch);
  const queryBlocks = Math.max(1, Math.ceil(lqPerRequest / 64));
  const kvBlocks = Math.max(1, Math.ceil(lkvPerRequest / 64));
  const hbmBytes = qBytes + kvUnique + outBytes;
  const l2Bytes = qBytes * kvBlocks + kvUnique * queryBlocks + outBytes;
  const matmulFlops = 2 * params.A * params.Hq * (isMla ? params.dq + dkv : params.dq + params.dv);
  const softmaxFlops = 5 * params.A * params.Hq;
  const peak = peakFor(device, precision.activation.compute);
  const computeS =
    matmulFlops / Math.max(1, peak * rates.compute) +
    softmaxFlops / Math.max(1, device.vectorFlops * rates.vector);
  const hbmS = hbmBytes / Math.max(1, device.hbmBw * rates.hbm);
  const l2S = l2Bytes / Math.max(1, device.l2Bw * rates.l2);
  const fixedS = device.launchS;
  const durationS = fixedS + Math.max(computeS, hbmS, l2S);
  return finishOp(ctx, {
    id: params.id,
    kind: params.kind ?? (isMla ? "attention_mla" : "attention_gqa"),
    opClass: "attention",
    shape: {
      A: params.A,
      Lq: params.Lq,
      Lkv: params.Lkv,
      Hq: params.Hq,
      Hkv: kvHeads,
      dq: params.dq,
      dv: params.dv,
      ...(isMla ? { dkv } : {}),
    },
    dtype: `${actStorage}/${kvStorage}->${precision.activation.compute}`,
    unit: "FLOP",
    calls: params.calls ?? 1,
    flops: matmulFlops + softmaxFlops,
    hbmBytes,
    l2Bytes,
    computeS,
    hbmS,
    l2S,
    fixedS,
    durationS,
    formulaId: isMla ? "attention.mla.v1" : "attention.gqa.v1",
    inputs: {
      A: params.A,
      Lq: params.Lq,
      Lkv: params.Lkv,
      Hq: params.Hq,
      Hkv: kvHeads,
      dq: params.dq,
      dv: params.dv,
      dkv: isMla ? dkv : 0,
      queryBlocks,
      kvBlocks,
      matmulFlops,
      softmaxFlops,
      kvBytes: kvUnique,
      qBytes,
      outBytes,
      peak: peak * rates.compute,
    },
    assumptions: [
      "FlashAttention 不物化完整分数矩阵",
      "KV 读取按 query block 复用；HBM 计唯一 KV，L2 计重复访问",
      ...(isMla ? ["MLA 为吸收路径简化代理；压缩缓存不按完整 KV 重复计费"] : []),
    ],
    sourceIds: params.sourceIds ?? [params.id],
  });
}
