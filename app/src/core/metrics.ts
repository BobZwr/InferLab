import type { DeviceSpec, DType, FlopsBreakdown, OpCost, Phase } from "../schema/types";
import { peakFor } from "./ir/shapes";

const DTYPES = new Set<DType>([
  "BF16",
  "FP16",
  "FP8",
  "MXFP8",
  "MXFP4",
  "FP4",
  "W4A8",
  "W4A4",
  "INT8",
]);

function computeDtype(op: OpCost): DType | null {
  const raw = op.dtype.includes("->") ? op.dtype.split("->").at(-1)?.trim() : op.dtype.trim();
  return raw && DTYPES.has(raw as DType) ? (raw as DType) : null;
}

/** Tensor-core throughput relative to BF16/FP16 (FP4:FP8:BF16:FP32 = 4:2:1:0.5). */
const DTYPE_RATE: Partial<Record<DType, number>> = {
  FP4: 4,
  MXFP4: 4,
  W4A4: 4,
  W4A8: 4,
  FP8: 2,
  MXFP8: 2,
  INT8: 2,
  BF16: 1,
  FP16: 1,
};

/** Convert per-op FLOPs to equivalent FLOPs of the target dtype. */
export function equivalentFlops(ops: OpCost[], target: DType): number {
  const targetRate = DTYPE_RATE[target] ?? 1;
  let total = 0;
  for (const op of ops) {
    if (op.flops <= 0) continue;
    const dtype = computeDtype(op) ?? "BF16";
    const rate = DTYPE_RATE[dtype] ?? 1;
    total += (op.flops * targetRate) / rate;
  }
  return total;
}

export function fp8EquivalentFlops(ops: OpCost[]): number {
  return equivalentFlops(ops, "FP8");
}

export interface WorkloadRatios {
  computeIntensity: number | null;
  flopsPerCapacity: number | null;
  bandwidthPerCapacity: number | null;
  flopsPerComm: number | null;
  flops: number;
  hbmBytes: number;
  wireBytes: number;
}

/** Deterministic per-step workload ratios over one phase ledger. */
export function workloadRatios(
  ops: OpCost[],
  phase: Phase,
  capacityBytes: number,
): WorkloadRatios {
  let flops = 0;
  let hbmBytes = 0;
  let wireBytes = 0;
  for (const op of ops) {
    if (op.phase !== phase) continue;
    flops += Math.max(0, op.flops);
    hbmBytes += Math.max(0, op.hbmBytes);
    wireBytes += Math.max(0, op.wireBytes);
  }
  return {
    computeIntensity: hbmBytes > 0 ? flops / hbmBytes : null,
    flopsPerCapacity: capacityBytes > 0 ? flops / capacityBytes : null,
    bandwidthPerCapacity: capacityBytes > 0 ? hbmBytes / capacityBytes : null,
    flopsPerComm: wireBytes > 0 ? flops / wireBytes : null,
    flops,
    hbmBytes,
    wireBytes,
  };
}

export function opPeakFlops(device: DeviceSpec, op: OpCost): number | null {
  if (op.opClass === "vector") return device.vectorFlops;
  if (op.opClass !== "gemm" && op.opClass !== "attention") return null;
  const dtype = computeDtype(op) ?? "BF16";
  return peakFor(device, dtype);
}

/** Per-op model FLOPs utilization; launch and memory stalls are included in duration. */
export function opMfu(device: DeviceSpec, op: OpCost): number | null {
  const peak = opPeakFlops(device, op);
  if (!peak || op.flops <= 0 || op.durationS <= 0) return null;
  return op.flops / (peak * op.durationS);
}

/** Per-op HBM utilization; only meaningful when the op actually moves HBM bytes. */
export function opMbu(device: DeviceSpec, op: OpCost): number | null {
  if (op.hbmBytes <= 0 || op.durationS <= 0 || device.hbmBw <= 0) return null;
  return op.hbmBytes / (device.hbmBw * op.durationS);
}

export interface PhaseUtilization {
  mfu: number | null;
  mbu: number | null;
  cbu: number | null;
  computeOps: number;
  durationS: number;
}

/**
 * Phase-level utilization over the candidate's op ledger.
 * MFU = sum(FLOPs / op peak) / sum(all op durations); MBU = sum(HBM bytes) / (sum(duration) × HBM BW).
 * CBU = sum(wire bytes / link capacity) / sum(duration), using the bottleneck link stored on comm ops.
 * This is an op-ledger metric, not a wall-clock cluster MFU: queueing and inter-op gaps are excluded.
 */
export function phaseUtilization(
  ops: OpCost[],
  device: DeviceSpec,
  phase: Phase,
): PhaseUtilization {
  const phaseOps = ops.filter((op) => op.phase === phase);
  let idealComputeS = 0;
  let idealCommS = 0;
  let hbmBytes = 0;
  let durationS = 0;
  let computeOps = 0;
  for (const op of phaseOps) {
    durationS += op.durationS;
    hbmBytes += op.hbmBytes;
    const peak = opPeakFlops(device, op);
    if (peak && op.flops > 0) {
      idealComputeS += op.flops / peak;
      computeOps++;
    }
    if (op.opClass === "comm" && op.wireBytes > 0) {
      const capacity = Number(op.inputs.capacityBw ?? op.inputs.linkBw ?? 0);
      if (capacity > 0) idealCommS += op.wireBytes / capacity;
    }
  }
  return {
    mfu: durationS > 0 && idealComputeS > 0 ? idealComputeS / durationS : null,
    mbu: durationS > 0 && hbmBytes > 0 ? hbmBytes / (device.hbmBw * durationS) : null,
    cbu: durationS > 0 && idealCommS > 0 ? idealCommS / durationS : null,
    computeOps,
    durationS,
  };
}

function flopsCategory(kind: string): Exclude<keyof FlopsBreakdown, "total"> {
  if (
    kind.includes("attention") ||
    kind === "q_proj" ||
    kind === "kv_proj" ||
    kind === "rope" ||
    kind === "attn_gate" ||
    kind === "qk_norm" ||
    kind.startsWith("linear_") ||
    kind.startsWith("indexer_") ||
    kind === "mla_q_down" ||
    kind === "mla_q_up" ||
    kind === "mla_kv_down" ||
    kind === "wq_a" ||
    kind === "wq_b" ||
    kind === "wkv" ||
    kind === "wo_a" ||
    kind === "wo_b" ||
    kind.startsWith("compressor_") ||
    kind === "attention_csa_window" ||
    kind === "attention_csa_comp" ||
    kind === "dspark_attention"
  ) {
    return "attention";
  }
  if (
    kind.includes("moe") ||
    kind.startsWith("grouped_") ||
    kind.startsWith("dspark_grouped_") ||
    kind === "router" ||
    kind === "topk" ||
    kind.startsWith("shared_")
  ) {
    return "moe";
  }
  if (kind === "gate_up" || kind === "swiglu" || kind === "down") {
    return "ffn";
  }
  if (
    kind === "embedding" ||
    kind === "lm_head" ||
    kind === "sampler" ||
    kind === "final_norm" ||
    kind === "tokenizer"
  ) {
    return "head";
  }
  return "other";
}

/** Aggregate FLOPs by model component for one phase. */
export function flopsBreakdown(ops: OpCost[], phase: Phase): FlopsBreakdown {
  const totals: FlopsBreakdown = {
    attention: 0,
    moe: 0,
    ffn: 0,
    head: 0,
    other: 0,
    total: 0,
  };
  for (const op of ops) {
    if (op.phase !== phase || op.flops <= 0) continue;
    const category = flopsCategory(op.kind);
    totals[category] += op.flops;
    totals.total += op.flops;
  }
  return totals;
}
