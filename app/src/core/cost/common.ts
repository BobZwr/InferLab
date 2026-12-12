import type {
  Bound,
  DeviceSpec,
  EfficiencyProfile,
  OpClass,
  OpCost,
  Phase,
  TopologySpec,
} from "../../schema/types";
import type { ResolvedPrecision } from "../ir/shapes";

export interface CostContext {
  device: DeviceSpec;
  topology: TopologySpec;
  precision: ResolvedPrecision;
  efficiency: EfficiencyProfile;
  mode: "theory" | "expected";
  phase: Phase;
  rank: number;
  layer: number;
}

export interface EffectiveRates {
  compute: number;
  vector: number;
  hbm: number;
  l2: number;
  network: number;
  host: number;
}

export function effectiveRates(ctx: CostContext): EffectiveRates {
  if (ctx.mode === "theory") {
    return { compute: 1, vector: 1, hbm: 1, l2: 1, network: 1, host: 1 };
  }
  return {
    compute: ctx.efficiency.compute,
    vector: ctx.efficiency.vector,
    hbm: ctx.efficiency.hbm,
    l2: ctx.efficiency.l2,
    network: ctx.efficiency.network,
    host: ctx.efficiency.host,
  };
}

export function pickBound(
  computeS: number,
  hbmS: number,
  l2S: number,
  fixedS: number,
  networkS = 0,
): Bound {
  const values: Array<[Bound, number]> = [
    ["compute", computeS],
    ["hbm", hbmS],
    ["l2", l2S],
    ["network", networkS],
    ["host", 0],
    ["fixed", fixedS],
  ];
  let best: Bound = "fixed";
  let max = 0;
  for (const [name, value] of values) {
    if (value > max) {
      max = value;
      best = name;
    }
  }
  return max > 0 ? best : "fixed";
}

export interface OpArgs {
  id: string;
  kind: string;
  opClass: OpClass;
  shape: Record<string, number>;
  dtype: string;
  unit: string;
  calls?: number;
  flops?: number;
  hbmBytes?: number;
  l2Bytes?: number;
  wireBytes?: number;
  computeS?: number;
  hbmS?: number;
  l2S?: number;
  fixedS?: number;
  durationS?: number;
  bound?: Bound;
  formulaId: string;
  inputs: Record<string, number | string>;
  assumptions?: string[];
  sourceIds?: string[];
}

export function finishOp(ctx: CostContext, args: OpArgs): OpCost {
  const computeS = args.computeS ?? 0;
  const hbmS = args.hbmS ?? 0;
  const l2S = args.l2S ?? 0;
  const fixedS = args.fixedS ?? 0;
  const wireBytes = args.wireBytes ?? 0;
  const networkS = args.opClass === "comm" ? (args.durationS ?? 0) : 0;
  const durationS = args.durationS ?? fixedS + Math.max(computeS, hbmS, l2S);
  return {
    id: args.id,
    layer: ctx.layer,
    rank: ctx.rank,
    phase: ctx.phase,
    kind: args.kind,
    opClass: args.opClass,
    shape: args.shape,
    dtype: args.dtype,
    unit: args.unit,
    calls: args.calls ?? 1,
    flops: args.flops ?? 0,
    hbmBytes: args.hbmBytes ?? 0,
    l2Bytes: args.l2Bytes ?? 0,
    wireBytes,
    computeS,
    hbmS,
    l2S,
    fixedS,
    durationS,
    bound:
      args.bound ??
      pickBound(computeS, hbmS, l2S, fixedS, networkS),
    formulaId: args.formulaId,
    inputs: args.inputs,
    assumptions: args.assumptions ?? [],
    sourceIds: args.sourceIds ?? [],
  };
}
