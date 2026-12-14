import type { DeviceSpec, DType, OpCost, Phase } from "../schema/types";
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
  computeOps: number;
  durationS: number;
}

/**
 * Phase-level utilization over the candidate's op ledger.
 * MFU = sum(FLOPs / op peak) / sum(all op durations); MBU = sum(HBM bytes) / (sum(duration) × HBM BW).
 * This is an op-ledger metric, not a wall-clock cluster MFU: queueing and inter-op gaps are excluded.
 */
export function phaseUtilization(
  ops: OpCost[],
  device: DeviceSpec,
  phase: Phase,
): PhaseUtilization {
  const phaseOps = ops.filter((op) => op.phase === phase);
  let idealComputeS = 0;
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
  }
  return {
    mfu: durationS > 0 && idealComputeS > 0 ? idealComputeS / durationS : null,
    mbu: durationS > 0 && hbmBytes > 0 ? hbmBytes / (device.hbmBw * durationS) : null,
    computeOps,
    durationS,
  };
}
