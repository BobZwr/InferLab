import type {
  DeviceSpec,
  ModelSpec,
  Parallel,
  Scene,
  TopologySpec,
} from "../../schema/types";
import { ErrorCodes, EstimatorError } from "../../schema/errors";
import type { ResolvedPrecision } from "../ir/shapes";

export type GroupKind = "tp" | "pp" | "dp" | "pcp" | "dcp" | "ep";

export interface Placement {
  scene: Scene;
  model: ModelSpec;
  device: DeviceSpec;
  topology: TopologySpec;
  precision: ResolvedPrecision;
  world: number;
  layersPerStage: number[][];
  stageOfLayer: number[];
  localQHeads: number;
  localKvHeads: number;
  kvReplication: number;
  maxLocalExperts: number;
  notes: string[];
}

export interface RankCoord {
  tp: number;
  pp: number;
  dp: number;
  cp: number;
}

export function worldSize(parallel: Parallel): number {
  return parallel.tp * parallel.pp * parallel.dp * parallel.pcp;
}

export function rankOf(parallel: Parallel, coord: RankCoord): number {
  return (((coord.pp * parallel.dp + coord.dp) * parallel.pcp + coord.cp) * parallel.tp + coord.tp) >>> 0;
}

export function domainOf(rank: number, topology: TopologySpec): number {
  return Math.floor(rank / topology.cardsPerDomain);
}

export function epRankOf(parallel: Parallel, tp: number, dp: number): number {
  return (dp * parallel.tp + tp) % parallel.ep;
}

export function dcpRankOf(parallel: Parallel, tp: number): number {
  return tp % parallel.dcp;
}

export function splitLayers(numLayers: number, pp: number): number[][] {
  const base = Math.floor(numLayers / pp);
  const remainder = numLayers % pp;
  const stages: number[][] = [];
  let cursor = 0;
  for (let stage = 0; stage < pp; stage++) {
    const count = base + (stage < remainder ? 1 : 0);
    stages.push(Array.from({ length: count }, (_, i) => cursor + i));
    cursor += count;
  }
  return stages;
}

export function expertOwnership(experts: number, ep: number, epRank: number): number[] {
  if (experts <= 0) return [];
  const base = Math.floor(experts / ep);
  const remainder = experts % ep;
  const count = base + (epRank < remainder ? 1 : 0);
  return Array.from({ length: count }, (_, i) => epRank + i * ep);
}

export function buildPlacement(
  scene: Scene,
  model: ModelSpec,
  device: DeviceSpec,
  topology: TopologySpec,
  precision: ResolvedPrecision,
): Placement {
  const p = scene.parallel;
  const notes: string[] = [];
  if (model.qHeads % p.tp !== 0) {
    throw new EstimatorError(
      ErrorCodes.headDivisibility,
      "parallel.tp",
      `Q 头 ${model.qHeads} 无法被 TP=${p.tp} 整除`,
    );
  }
  if ((p.tp * p.dp) % p.ep !== 0) {
    throw new EstimatorError(
      ErrorCodes.epDivisibility,
      "parallel.ep",
      `TP×DP=${p.tp * p.dp} 无法整除 EP=${p.ep}`,
    );
  }
  if (p.tp % p.dcp !== 0) {
    throw new EstimatorError(
      ErrorCodes.dcpDivisibility,
      "parallel.dcp",
      `TP=${p.tp} 无法整除 DCP=${p.dcp}`,
    );
  }
  if (p.pp > model.numLayers) {
    throw new EstimatorError(
      ErrorCodes.schemaInvalid,
      "parallel.pp",
      `PP=${p.pp} 大于模型层数 ${model.numLayers}，会出现空 stage`,
    );
  }
  if (model.ffn === "dense" && p.ep > 1) {
    notes.push("稠密模型设置 EP>1 不会切分专家；EP 仅影响分组检查。");
  }
  if (model.ffn === "moe" && p.ep > model.experts) {
    throw new EstimatorError(
      ErrorCodes.epDivisibility,
      "parallel.ep",
      `EP=${p.ep} 大于专家数 ${model.experts}`,
    );
  }
  const world = worldSize(p);
  if (world > topology.cards) {
    throw new EstimatorError(
      ErrorCodes.worldOverflow,
      "parallel",
      `world=${world} 超出拓扑 ${topology.id} 的 ${topology.cards} 卡`,
    );
  }
  const localKvHeads =
    model.attention === "MLA" ? 1 : Math.max(1, Math.ceil(model.kvHeads / p.tp));
  const kvReplication =
    model.attention === "MLA" ? 1 : Math.max(1, Math.ceil(p.tp / model.kvHeads));
  if (kvReplication > 1) {
    notes.push(`KV 头不足：每 rank ${localKvHeads} 个 KV 头，复制 ${kvReplication} 份。`);
  }
  const layersPerStage = splitLayers(model.numLayers, p.pp);
  const stageOfLayer = layersPerStage.flatMap((layers, stage) =>
    layers.map((layer) => ({ layer, stage })),
  ).reduce<number[]>((acc, item) => {
    acc[item.layer] = item.stage;
    return acc;
  }, Array.from({ length: model.numLayers }, () => 0));
  const maxLocalExperts = model.ffn === "moe" ? Math.ceil(model.experts / p.ep) : 0;
  return {
    scene,
    model,
    device,
    topology,
    precision,
    world,
    layersPerStage,
    stageOfLayer,
    localQHeads: model.qHeads / p.tp,
    localKvHeads,
    kvReplication,
    maxLocalExperts,
    notes,
  };
}

export function groupMembers(
  parallel: Parallel,
  kind: GroupKind,
  coord: RankCoord,
): { members: number[]; groupId: number } {
  const { tp, pp, dp, pcp, dcp, ep } = parallel;
  const list: number[] = [];
  const add = (t: number, p: number, d: number, c: number) => {
    list.push(rankOf(parallel, { tp: t, pp: p, dp: d, cp: c }));
  };
  switch (kind) {
    case "tp": {
      for (let t = 0; t < tp; t++) add(t, coord.pp, coord.dp, coord.cp);
      return { members: list, groupId: (coord.pp * dp + coord.dp) * pcp + coord.cp };
    }
    case "dp": {
      for (let d = 0; d < dp; d++) add(coord.tp, coord.pp, d, coord.cp);
      return { members: list, groupId: (coord.pp * pcp + coord.cp) * tp + coord.tp };
    }
    case "pp": {
      for (let p = 0; p < pp; p++) add(coord.tp, p, coord.dp, coord.cp);
      return { members: list, groupId: ((coord.dp * pcp + coord.cp) * tp) + coord.tp };
    }
    case "pcp": {
      for (let c = 0; c < pcp; c++) add(coord.tp, coord.pp, coord.dp, c);
      return { members: list, groupId: (coord.pp * dp + coord.dp) * tp + coord.tp };
    }
    case "dcp": {
      const base = Math.floor(coord.tp / dcp) * dcp;
      for (let t = base; t < base + dcp; t++) add(t, coord.pp, coord.dp, coord.cp);
      return {
        members: list,
        groupId: (((coord.pp * dp + coord.dp) * pcp + coord.cp) * tp + base) / dcp + 1,
      };
    }
    case "ep": {
      const linear = coord.dp * tp + coord.tp;
      const groupIndex = Math.floor(linear / ep);
      const groupLinear = Array.from({ length: ep }, (_, i) => groupIndex * ep + i);
      for (const value of groupLinear) {
        const d = Math.floor(value / tp);
        const t = value % tp;
        add(t, coord.pp, d, coord.cp);
      }
      return {
        members: list,
        groupId: ((coord.pp * pcp + coord.cp) * (tp * dp)) / ep + groupIndex + 1,
      };
    }
  }
}

export function groupSize(parallel: Parallel, kind: GroupKind): number {
  switch (kind) {
    case "tp":
      return parallel.tp;
    case "dp":
      return parallel.dp;
    case "pp":
      return parallel.pp;
    case "pcp":
      return parallel.pcp;
    case "dcp":
      return parallel.dcp;
    case "ep":
      return parallel.ep;
  }
}
