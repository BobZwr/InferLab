import type { DType, DeviceSpec, PrecisionConfig } from "../../schema/types";
import { ErrorCodes, EstimatorError } from "../../schema/errors";

const DTYPE_BITS: Record<DType, number> = {
  BF16: 16,
  FP16: 16,
  FP8: 8,
  MXFP8: 8,
  MXFP4: 4,
  FP4: 4,
  W4A8: 4,
  W4A4: 4,
  INT8: 8,
};

export function nominalBytes(dtype: DType): number {
  return DTYPE_BITS[dtype] / 8;
}

/** Storage bytes including block scales for MXFP8/MXFP4. */
export function storageBytes(elements: number, dtype: DType): number {
  if (elements <= 0) return 0;
  const bits = DTYPE_BITS[dtype];
  const data = Math.ceil((elements * bits) / 8);
  const scale = dtype === "MXFP4" || dtype === "MXFP8" ? Math.ceil(elements / 32) : 0;
  return data + scale;
}

export function bytesPerElement(dtype: DType): number {
  return nominalBytes(dtype);
}

export function averageBytesPerElement(dtype: DType): number {
  return storageBytes(1_000_003, dtype) / 1_000_003;
}

function aliasStorage(dtype: DType): DType {
  if (dtype === "W4A8" || dtype === "W4A4") return "FP4";
  return dtype;
}

function aliasCompute(dtype: DType): DType {
  if (dtype === "W4A8") return "FP8";
  if (dtype === "W4A4") return "FP4";
  return dtype;
}

function supports(device: DeviceSpec, dtype: DType): boolean {
  if (device.supportedDtypes.includes(dtype)) return true;
  if (dtype === "FP4") return device.supportedDtypes.includes("MXFP4");
  if (dtype === "MXFP4") return device.supportedDtypes.includes("FP4");
  if (dtype === "MXFP8") return device.supportedDtypes.includes("FP8");
  return false;
}

function native(device: DeviceSpec, dtype: DType): boolean {
  if (device.nativeDtypes.includes(dtype)) return true;
  if (dtype === "FP4") return device.nativeDtypes.includes("MXFP4");
  if (dtype === "MXFP4") return device.nativeDtypes.includes("FP4");
  return false;
}

function candidateChain(requested: DType): DType[] {
  switch (requested) {
    case "MXFP8":
      return ["MXFP8", "FP8", "BF16", "FP16"];
    case "MXFP4":
      return ["MXFP4", "FP4", "FP8", "BF16", "FP16"];
    case "FP4":
      return ["FP4", "MXFP4", "FP8", "BF16", "FP16"];
    case "FP8":
      return ["FP8", "BF16", "FP16"];
    case "INT8":
      return ["INT8", "FP8", "BF16", "FP16"];
    case "W4A8":
      return ["FP4", "MXFP4", "FP8", "BF16", "FP16"];
    case "W4A4":
      return ["FP4", "MXFP4", "BF16", "FP16"];
    case "BF16":
      return ["BF16", "FP16"];
    case "FP16":
      return ["FP16", "BF16"];
  }
}

export interface ResolvedRole {
  requested: DType;
  storage: DType;
  compute: DType;
  fallback: boolean;
  native: boolean;
  notes: string[];
}

export interface ResolvedPrecision {
  weight: ResolvedRole;
  activation: ResolvedRole;
  q: ResolvedRole;
  kv: ResolvedRole;
  linear: ResolvedRole;
  expert: ResolvedRole;
  conversion: boolean;
  notes: string[];
}

function resolveRole(requested: DType, device: DeviceSpec, role: string): ResolvedRole {
  const chain = candidateChain(requested);
  const chosen = chain.find((dtype) => supports(device, dtype));
  if (!chosen) {
    throw new EstimatorError(
      ErrorCodes.unsupportedDtype,
      `precision.${role}`,
      `${role}=${requested} 在 ${device.id} 上没有可执行精度路径`,
    );
  }
  let storage = aliasStorage(chosen);
  if (storage === "FP4" && !device.supportedDtypes.includes("FP4") && device.supportedDtypes.includes("MXFP4")) {
    storage = "MXFP4";
  } else if (storage === "MXFP4" && !device.supportedDtypes.includes("MXFP4") && device.supportedDtypes.includes("FP4")) {
    storage = "FP4";
  }
  let compute = aliasCompute(requested);
  if (!supports(device, compute)) compute = storage;
  if (compute === "FP4" && !supports(device, "FP4")) compute = "BF16";
  if (compute === "MXFP4" && !supports(device, "MXFP4")) compute = "FP8";
  const notes: string[] = [];
  if (chosen !== requested) {
    notes.push(`${role}: ${requested} → ${chosen}（回退）`);
  }
  return {
    requested,
    storage,
    compute,
    fallback: chosen !== requested,
    native: native(device, chosen),
    notes,
  };
}

export function resolvePrecision(precision: PrecisionConfig, device: DeviceSpec): ResolvedPrecision {
  const weight = resolveRole(precision.w, device, "w");
  const activation = resolveRole(precision.a, device, "a");
  const q = resolveRole(precision.q, device, "q");
  const kv = resolveRole(precision.kv, device, "kv");
  const linear = resolveRole(precision.linear, device, "linear");
  const expert = resolveRole(precision.expert, device, "expert");
  const notes = [
    ...weight.notes,
    ...activation.notes,
    ...q.notes,
    ...kv.notes,
    ...linear.notes,
    ...expert.notes,
  ];
  return {
    weight,
    activation,
    q,
    kv,
    linear,
    expert,
    conversion: weight.storage !== activation.compute || activation.storage !== activation.compute,
    notes,
  };
}

export function peakFor(device: DeviceSpec, dtype: DType): number {
  const direct = device.dtypePeak[dtype];
  if (direct) return direct;
  if (dtype === "FP4" && device.dtypePeak.MXFP4) return device.dtypePeak.MXFP4;
  if (dtype === "MXFP4" && device.dtypePeak.FP4) return device.dtypePeak.FP4;
  if (dtype === "MXFP8" && device.dtypePeak.FP8) return device.dtypePeak.FP8;
  return device.denseFlops;
}

export function activationBytes(elements: number, precision: ResolvedPrecision): number {
  return storageBytes(elements, precision.activation.storage);
}

export function weightBytes(elements: number, precision: ResolvedPrecision): number {
  return storageBytes(elements, precision.weight.storage);
}

export function kvBytes(elements: number, precision: ResolvedPrecision): number {
  return storageBytes(elements, precision.kv.storage);
}

/** Conversion/unpack work for a concrete weight/activation pair. */
export function roleConversionWork(
  weightElements: number,
  weight: ResolvedRole,
  activation: ResolvedRole,
): { flops: number; bytes: number } {
  if (weight.storage === activation.compute && activation.storage === activation.compute) {
    return { flops: 0, bytes: 0 };
  }
  return {
    flops: weightElements * 2,
    bytes: storageBytes(weightElements, weight.storage) * 2,
  };
}

/** Conversion/unpack work for quantized weights, expressed as vector FLOPs and bytes. */
export function conversionWork(
  weightElements: number,
  precision: ResolvedPrecision,
): { flops: number; bytes: number } {
  return roleConversionWork(weightElements, precision.weight, precision.activation);
}
