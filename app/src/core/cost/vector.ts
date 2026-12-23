import type { OpCost } from "../../schema/types";
import { type CostContext, effectiveRates, finishOp } from "./common";

export interface VectorParams {
  id: string;
  elements: number;
  instructions: number;
  readBytes: number;
  writeBytes: number;
  reuseBytes?: number;
  workingSetBytes?: number;
  kind?: string;
  formulaId?: string;
  sourceIds?: string[];
  calls?: number;
  assumptions?: string[];
}

export function vectorCost(ctx: CostContext, params: VectorParams): OpCost {
  const { device, precision } = ctx;
  const rates = effectiveRates(ctx);
  const elements = Math.max(0, params.elements);
  const flops = elements * Math.max(0, params.instructions);
  const reuse = Math.max(0, params.reuseBytes ?? 0);
  const workingSet = Math.max(1, params.workingSetBytes ?? 1);
  const cache = Math.max(1, device.l2Bytes);
  const hit = ctx.mode === "expected" ? 1 / (1 + (workingSet / cache) ** 2) : 0;
  const compulsory = Math.max(0, params.readBytes) + Math.max(0, params.writeBytes);
  const hbmBytes = compulsory + (1 - hit) * reuse;
  const l2Bytes = compulsory + reuse;
  const computeS = flops / Math.max(1, device.vectorFlops * rates.vector);
  const hbmS = hbmBytes / Math.max(1, device.hbmBw * rates.hbm);
  const l2S = l2Bytes / Math.max(1, device.l2Bw * rates.l2);
  const fixedS = elements > 0 ? device.launchS : 0;
  const durationS = fixedS + Math.max(computeS, hbmS, l2S);
  return finishOp(ctx, {
    id: params.id,
    kind: params.kind ?? "vector",
    opClass: "vector",
    shape: { elements, instructions: params.instructions },
    dtype: precision.activation.compute,
    unit: "FLOP",
    calls: params.calls ?? 1,
    flops,
    hbmBytes,
    l2Bytes,
    computeS,
    hbmS,
    l2S,
    fixedS,
    durationS,
    formulaId: params.formulaId ?? "vector.v1",
    inputs: {
      elements,
      instructions: params.instructions,
      compulsoryBytes: compulsory,
      readBytes: Math.max(0, params.readBytes),
      writeBytes: Math.max(0, params.writeBytes),
      reuseBytes: reuse,
      hitRatio: hit,
      workingSetBytes: workingSet,
      l2Bytes: device.l2Bytes,
      vectorPeak: device.vectorFlops * rates.vector,
    },
    assumptions: [
      ctx.mode === "theory" ? "理论档复用命中 h=0，单列复用假设" : "可复用流量按 h=1/(1+(W/C)^2) 估计",
      ...(params.assumptions ?? []),
    ],
    sourceIds: params.sourceIds ?? [params.id],
  });
}
