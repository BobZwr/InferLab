import type { OpCost } from "../../schema/types";
import {
  peakFor,
  storageBytes,
  roleConversionWork,
  type ResolvedRole,
} from "../ir/shapes";
import { type CostContext, effectiveRates, finishOp } from "./common";

export interface GemmParams {
  id: string;
  M: number;
  N: number;
  K: number;
  G?: number;
  kind?: string;
  sourceIds?: string[];
  calls?: number;
  assumptions?: string[];
  /** Override weight/activation precision for this GEMM (e.g. routed experts). */
  weight?: ResolvedRole;
  activation?: ResolvedRole;
}

interface GemmCandidate {
  m: number;
  n: number;
  k: number;
  s: number;
  tiles: number;
  etaWave: number;
  etaPad: number;
  etaK: number;
  weightPasses: number;
  l2ResidentFraction: number;
  weightHbmExtra: number;
  computeS: number;
  hbmS: number;
  l2S: number;
  hbmBytes: number;
  l2Bytes: number;
  durationS: number;
}

function divisorsForSplitK(K: number, k: number): number[] {
  const maxS = Math.max(1, Math.min(8, Math.floor(K / k)));
  const out: number[] = [];
  for (let s = 1; s <= maxS; s++) out.push(s);
  return out;
}

function tileCandidates(m: number, n: number, k: number): Array<{ m: number; n: number; k: number }> {
  const list = [{ m, n, k }];
  const halfM = Math.max(8, Math.floor(m / 2));
  const halfN = Math.max(8, Math.floor(n / 2));
  if (halfM !== m || halfN !== n) list.push({ m: halfM, n: halfN, k });
  return list;
}

export function gemmCost(ctx: CostContext, params: GemmParams): OpCost {
  const { device, precision } = ctx;
  const rates = effectiveRates(ctx);
  const G = params.G ?? 1;
  const M = params.M;
  const N = params.N;
  const K = params.K;
  const weightRole = params.weight ?? precision.weight;
  const activationRole = params.activation ?? precision.activation;
  if (G <= 0 || M <= 0 || N <= 0 || K <= 0) {
    return finishOp(ctx, {
      id: params.id,
      kind: params.kind ?? "gemm",
      opClass: "gemm",
      shape: { M, N, K, G },
      dtype: activationRole.compute,
      unit: "FLOP",
      formulaId: "gemm.empty",
      inputs: { M, N, K, G },
      assumptions: ["零规模 GEMM：跳过"],
      sourceIds: params.sourceIds ?? [params.id],
    });
  }

  const computeDtype = activationRole.compute;
  const peak = peakFor(device, computeDtype);
  const weightElements = G * K * N;
  const actElementsIn = G * M * K;
  const outElements = G * M * N;
  const aBytes = storageBytes(actElementsIn, activationRole.storage);
  const wBytes = storageBytes(weightElements, weightRole.storage);
  const cBytes = storageBytes(outElements, activationRole.storage);
  const actBytesIn = aBytes / actElementsIn;
  const actBytesOut = cBytes / outElements;
  const weightBytes = wBytes / weightElements;
  const conversion = roleConversionWork(weightElements, weightRole, activationRole);
  const conversionComputeS =
    conversion.flops / Math.max(1, device.vectorFlops * rates.vector);
  const conversionHbmBytes = conversion.bytes;
  const flops = 2 * G * M * N * K;

  let best: GemmCandidate | null = null;
  for (const tile of tileCandidates(device.tile.m, device.tile.n, device.tile.k)) {
    const baseTiles = G * Math.ceil(M / tile.m) * Math.ceil(N / tile.n);
    const splitEligible = baseTiles < device.units && M < tile.m;
    const splitCandidates = splitEligible ? divisorsForSplitK(K, tile.k) : [1];
    for (const s of splitCandidates) {
      const tiles = baseTiles * s;
      const waves = Math.ceil(tiles / device.units);
      const etaWave = tiles / Math.max(1, waves * device.units);
      const etaPad =
        (M * N) /
        Math.max(1, Math.ceil(M / tile.m) * tile.m * Math.ceil(N / tile.n) * tile.n);
      const etaKPad =
        K / Math.max(1, s * Math.ceil(K / (s * tile.k)) * tile.k);
      // Four-stage K pipeline proxy: shallow K cannot fill the pipeline.
      const etaKFill = Math.min(1, K / Math.max(1, tile.k * 4));
      const etaK = etaKPad * etaKFill;
      const effectivePeak = peak * rates.compute * etaWave * etaPad * etaK;
      const computeS = flops / Math.max(1, effectivePeak) + conversionComputeS;
      const splitIO = 2 * G * M * N * actBytesOut * (s - 1);
      const weightPasses = Math.ceil(M / tile.m);
      const l2Capacity = Math.max(1, device.l2Bytes * 0.8);
      const l2ResidentFraction = Math.min(1, l2Capacity / Math.max(1, wBytes));
      const weightHbmExtra = wBytes * Math.max(0, weightPasses - 1) * (1 - l2ResidentFraction);
      const hbmBytes = aBytes + wBytes + cBytes + splitIO + conversionHbmBytes + weightHbmExtra;
      const l2Bytes =
        actElementsIn * actBytesIn * Math.ceil(N / tile.n) +
        weightElements * weightBytes * weightPasses * l2ResidentFraction +
        outElements * actBytesOut +
        splitIO;
      const hbmS = hbmBytes / Math.max(1, device.hbmBw * rates.hbm);
      const l2S = l2Bytes / Math.max(1, device.l2Bw * rates.l2);
      const fixedS = device.launchS;
      const durationS = fixedS + Math.max(computeS, hbmS, l2S);
      if (!best || durationS < best.durationS) {
        best = {
          ...tile,
          s,
          tiles,
          etaWave,
          etaPad,
          etaK,
          weightPasses,
          l2ResidentFraction,
          weightHbmExtra,
          computeS,
          hbmS,
          l2S,
          hbmBytes,
          l2Bytes,
          durationS,
        };
      }
    }
  }

  const chosen = best!;
  return finishOp(ctx, {
    id: params.id,
    kind: params.kind ?? "gemm",
    opClass: "gemm",
    shape: { M, N, K, G },
    dtype: `${activationRole.storage}/${weightRole.storage}->${computeDtype}`,
    unit: "FLOP",
    calls: params.calls ?? 1,
    flops,
    hbmBytes: chosen.hbmBytes,
    l2Bytes: chosen.l2Bytes,
    computeS: chosen.computeS,
    hbmS: chosen.hbmS,
    l2S: chosen.l2S,
    fixedS: device.launchS,
    durationS: chosen.durationS,
    formulaId: "gemm.v1",
    inputs: {
      M,
      N,
      K,
      G,
      tileM: chosen.m,
      tileN: chosen.n,
      tileK: chosen.k,
      splitK: chosen.s,
      tiles: chosen.tiles,
      etaWave: chosen.etaWave,
      etaPad: chosen.etaPad,
      etaK: chosen.etaK,
      effectivePeak: peak * rates.compute * chosen.etaWave * chosen.etaPad * chosen.etaK,
      hbmBW: device.hbmBw * rates.hbm,
      l2BW: device.l2Bw * rates.l2,
      launchS: device.launchS,
      conversionFlops: conversion.flops,
      conversionBytes: conversion.bytes,
      weightPasses: chosen.weightPasses,
      l2ResidentFraction: chosen.l2ResidentFraction,
      weightHbmExtra: chosen.weightHbmExtra,
    },
    assumptions: [
      "dispatch/tail 未校准，按 0 计",
      "K 流水填充按 4 级 proxy 计；未用实测校准",
      "量化 scale 已含在 storageBytes，不重复计入 metadata",
      "split-K>1 的部分和往返计入 splitIO，归约不再重复计时",
      "L2 容量不足以常驻全部权重时，缺失部分按每 M tile 重读 HBM 计",
      ...(params.assumptions ?? []),
    ],
    sourceIds: params.sourceIds ?? [params.id],
  });
}
