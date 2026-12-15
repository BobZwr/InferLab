import type { OpCost, TopologySpec } from "../../schema/types";
import { ErrorCodes, EstimatorError } from "../../schema/errors";
import { domainOf } from "../placement/ranks";
import { type CostContext, effectiveRates, finishOp } from "./common";

export type CommAlgorithm = "allreduce" | "alltoall" | "allgather" | "reducescatter" | "sendrecv";

export interface CommParams {
  id: string;
  algorithm: CommAlgorithm;
  members: number[];
  bytes: number;
  remoteBytes?: number;
  kind?: string;
  sourceIds?: string[];
}

function ringAllReduce(p: number, bytes: number, startup: number, bw: number): number {
  if (p <= 1) return 0;
  return 2 * (p - 1) * startup + (2 * (p - 1) * bytes) / Math.max(1, p * bw);
}

function ringAllGather(p: number, bytes: number, startup: number, bw: number): number {
  if (p <= 1) return 0;
  return (p - 1) * startup + ((p - 1) * bytes) / Math.max(1, p * bw);
}

function ringReduceScatter(p: number, bytes: number, startup: number, bw: number): number {
  if (p <= 1) return 0;
  return (p - 1) * startup + ((p - 1) * bytes) / Math.max(1, p * bw);
}

function allToAll(p: number, remoteBytes: number, startup: number, bw: number): number {
  if (p <= 1) return 0;
  return (p - 1) * startup + remoteBytes / Math.max(1, bw);
}

function requireInter(topology: TopologySpec): { bw: number; startup: number } {
  if (!topology.interBw || topology.interStartupS === null) {
    throw new EstimatorError(
      ErrorCodes.unsupportedCrossDomain,
      "topology.interBw",
      `${topology.id} 没有跨域带宽/启动规格，跨域候选被拒绝`,
    );
  }
  return { bw: topology.interBw, startup: topology.interStartupS };
}

export function commCost(ctx: CostContext, params: CommParams): OpCost {
  const rates = effectiveRates(ctx);
  const members = [...new Set(params.members)].sort((a, b) => a - b);
  const p = members.length;
  const bytes = Math.max(0, params.bytes);
  const remoteBytes = Math.max(0, params.remoteBytes ?? bytes * ((p - 1) / Math.max(1, p)));
  const domains = [...new Set(members.map((rank) => domainOf(rank, ctx.topology)))];
  const intraBw = ctx.topology.intraBw * rates.network;
  const intraStartup = ctx.topology.intraStartupS;
  let duration = 0;
  let path = "local";
  let interBytes = 0;
  if (p > 1) {
    if (domains.length <= 1) {
      path = "intra";
      switch (params.algorithm) {
        case "allreduce":
          duration = ringAllReduce(p, bytes, intraStartup, intraBw);
          break;
        case "allgather":
        case "reducescatter":
          duration = ringAllGather(p, bytes, intraStartup, intraBw);
          break;
        case "alltoall":
        case "sendrecv":
          duration = allToAll(p, remoteBytes, intraStartup, intraBw);
          break;
      }
    } else {
      path = "hierarchical";
      const inter = requireInter(ctx.topology);
      const interBw = inter.bw * rates.network;
      const perDomain = Math.max(1, Math.ceil(p / domains.length));
      if (params.algorithm === "allreduce") {
        const shard = bytes / perDomain;
        duration =
          ringReduceScatter(perDomain, bytes, intraStartup, intraBw) +
          ringAllReduce(domains.length, shard, inter.startup, interBw) +
          ringAllGather(perDomain, shard, intraStartup, intraBw);
        interBytes = shard * (domains.length - 1);
      } else if (params.algorithm === "allgather" || params.algorithm === "reducescatter") {
        const shard = bytes / domains.length;
        duration =
          ringAllGather(perDomain, bytes, intraStartup, intraBw) +
          ringAllGather(domains.length, shard, inter.startup, interBw);
        interBytes = shard * (domains.length - 1);
      } else {
        duration =
          allToAll(perDomain, remoteBytes / domains.length, intraStartup, intraBw) +
          allToAll(domains.length, remoteBytes, inter.startup, interBw);
        interBytes = remoteBytes;
      }
    }
  }
  return finishOp(ctx, {
    id: params.id,
    kind: params.kind ?? `comm_${params.algorithm}`,
    opClass: "comm",
    shape: { p, bytes, remoteBytes },
    dtype: "interconnect",
    unit: "byte",
    calls: 1,
    flops: 0,
    hbmBytes: 0,
    l2Bytes: 0,
    wireBytes: bytes,
    computeS: 0,
    hbmS: 0,
    l2S: 0,
    fixedS: 0,
    durationS: duration,
    bound: "network",
    formulaId: `comm.${params.algorithm}.v1`,
    inputs: {
      algorithm: params.algorithm,
      p,
      domains: domains.length,
      path,
      bytes,
      remoteBytes,
      intraBw,
      intraStartupS: intraStartup,
      interBw: ctx.topology.interBw ? ctx.topology.interBw * rates.network : 0,
      capacityBw:
        path === "hierarchical" && ctx.topology.interBw
          ? Math.min(intraBw, ctx.topology.interBw * rates.network)
          : intraBw,
      interBytes,
      members: members.join(","),
    },
    assumptions: [
      "带宽为单向有效带宽",
      path === "hierarchical" ? "跨域按域内 RS/AG + 域间分片集合通信串联" : "域内 ring 模型",
    ],
    sourceIds: params.sourceIds ?? [params.id],
  });
}

export function kvTransferCost(
  ctx: CostContext,
  id: string,
  bytes: number,
  linkBw: number,
  setupS: number,
  sourceIds: string[] = [id],
): OpCost {
  const rates = effectiveRates(ctx);
  const effectiveBw = Math.max(1, linkBw * rates.network);
  const duration = setupS + bytes / effectiveBw;
  return finishOp(ctx, {
    id,
    kind: "kv_transfer",
    opClass: "comm",
    shape: { bytes },
    dtype: "interconnect",
    unit: "byte",
    wireBytes: bytes,
    durationS: duration,
    bound: "network",
    formulaId: "comm.kvtransfer.v1",
    inputs: { bytes, linkBw: effectiveBw, setupS },
    assumptions: ["单串行连接器；多通道共享带宽在 PD 聚合层处理"],
    sourceIds,
  });
}
