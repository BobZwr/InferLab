import type { DeviceSpec, DType } from "../schema/types";

export const PRECISIONS = ["BF16", "FP16", "W8A8", "MXFP8", "W4A8", "MXFP4", "W4A4"] as const;
export type PrecisionLabel = (typeof PRECISIONS)[number];
export type MatrixStatus = "native" | "fallback" | "proxy" | "unsupported" | "na";

export type OperatorKind =
  | "matmul"
  | "vector"
  | "attention"
  | "comm"
  | "data"
  | "moe"
  | "sparse";

export interface MatrixOperator {
  family: string;
  name: string;
  kind: OperatorKind;
}

const entries: Array<[string, string, OperatorKind]> = [
  ["Matrix", "Q", "matmul"],
  ["Matrix", "K", "matmul"],
  ["Matrix", "V", "matmul"],
  ["Matrix", "QKV", "matmul"],
  ["Matrix", "O", "matmul"],
  ["Matrix", "Gate", "matmul"],
  ["Matrix", "Up", "matmul"],
  ["Matrix", "GateUp", "matmul"],
  ["Matrix", "Down", "matmul"],
  ["Matrix", "LM Head", "matmul"],
  ["Expert", "Router", "moe"],
  ["Expert", "TopK", "moe"],
  ["Expert", "Permute", "moe"],
  ["Expert", "Unpermute", "moe"],
  ["Expert", "Grouped GateUp", "moe"],
  ["Expert", "Grouped Down", "moe"],
  ["Expert", "Shared FFN", "moe"],
  ["Expert", "Weighted Sum", "moe"],
  ["Attention", "QK", "attention"],
  ["Attention", "AV", "attention"],
  ["Attention", "Softmax", "attention"],
  ["Attention", "Flash P", "attention"],
  ["Attention", "Flash D", "attention"],
  ["Attention", "Paged D", "attention"],
  ["Attention", "SWA", "attention"],
  ["Attention", "MLA P", "attention"],
  ["Attention", "MLA D", "attention"],
  ["Attention", "KV Compress", "attention"],
  ["Attention", "KV Expand", "attention"],
  ["Attention", "RoPE", "attention"],
  ["Sparse & Linear", "Indexer", "sparse"],
  ["Sparse & Linear", "Index TopK", "sparse"],
  ["Sparse & Linear", "Gather KV", "sparse"],
  ["Sparse & Linear", "DSA", "sparse"],
  ["Sparse & Linear", "CSA", "sparse"],
  ["Sparse & Linear", "KDA P", "sparse"],
  ["Sparse & Linear", "KDA D", "sparse"],
  ["Sparse & Linear", "GDN P", "sparse"],
  ["Sparse & Linear", "GDN D", "sparse"],
  ["Sparse & Linear", "Causal Conv", "sparse"],
  ["Vector", "RMSNorm", "vector"],
  ["Vector", "LayerNorm", "vector"],
  ["Vector", "Add", "vector"],
  ["Vector", "Mul", "vector"],
  ["Vector", "SiLU", "vector"],
  ["Vector", "GELU", "vector"],
  ["Vector", "SwiGLU", "vector"],
  ["Vector", "Sigmoid", "vector"],
  ["Vector", "Residual Norm", "vector"],
  ["Vector", "Sampler", "vector"],
  ["Data & Quant", "Embedding", "data"],
  ["Data & Quant", "Copy", "data"],
  ["Data & Quant", "Transpose", "data"],
  ["Data & Quant", "Concat", "data"],
  ["Data & Quant", "KV Write", "data"],
  ["Data & Quant", "KV Read", "data"],
  ["Data & Quant", "Quantize", "data"],
  ["Data & Quant", "Dequantize", "data"],
  ["Data & Quant", "Scale Reduce", "data"],
  ["Comm", "AllReduce", "comm"],
  ["Comm", "AllGather", "comm"],
  ["Comm", "ReduceScatter", "comm"],
  ["Comm", "Dispatch", "comm"],
  ["Comm", "Combine", "comm"],
  ["Comm", "SendRecv", "comm"],
  ["Comm", "KV Transfer", "comm"],
  ["Comm", "CP Exchange", "comm"],
];

export const MATRIX_OPERATORS: MatrixOperator[] = entries.map(([family, name, kind]) => ({
  family,
  name,
  kind,
}));

export interface MatrixCell {
  precision: PrecisionLabel;
  status: MatrixStatus;
  note: string;
  measuredPrUs: number | null;
  measuredDtUs: number | null;
}

export interface MatrixRow {
  operator: MatrixOperator;
  cells: MatrixCell[];
}

function aliasSupported(device: DeviceSpec, dtype: DType): boolean {
  if (device.supportedDtypes.includes(dtype)) return true;
  if (dtype === "FP4") return device.supportedDtypes.includes("MXFP4");
  if (dtype === "MXFP4") return device.supportedDtypes.includes("FP4");
  return false;
}

function dtypesFor(label: PrecisionLabel): { weight: DType; activation: DType } {
  switch (label) {
    case "BF16":
      return { weight: "BF16", activation: "BF16" };
    case "FP16":
      return { weight: "FP16", activation: "FP16" };
    case "W8A8":
      return { weight: "INT8", activation: "INT8" };
    case "MXFP8":
      return { weight: "FP8", activation: "FP8" };
    case "W4A8":
      return { weight: "FP4", activation: "FP8" };
    case "MXFP4":
      return { weight: "MXFP4", activation: "MXFP4" };
    case "W4A4":
      return { weight: "FP4", activation: "FP4" };
  }
}

function fallbackAvailable(device: DeviceSpec, dtype: DType): boolean {
  if (dtype === "FP4" || dtype === "MXFP4") {
    return aliasSupported(device, "FP8") || aliasSupported(device, "BF16") || aliasSupported(device, "FP16");
  }
  if (dtype === "FP8") return aliasSupported(device, "BF16") || aliasSupported(device, "FP16");
  return false;
}

export function precisionMatrix(device: DeviceSpec): MatrixRow[] {
  return MATRIX_OPERATORS.map((operator) => ({
    operator,
    cells: PRECISIONS.map((precision) => {
      if (operator.kind === "comm") {
        return {
          precision,
          status: "na",
          note: "通信按带宽计，不按精度",
          measuredPrUs: null,
          measuredDtUs: null,
        };
      }
      if (operator.kind === "sparse") {
        return {
          precision,
          status: "proxy",
          note: "首版未实现稀疏/线性算子；状态为代理",
          measuredPrUs: null,
          measuredDtUs: null,
        };
      }
      const { weight, activation } = dtypesFor(precision);
      const weightOk = aliasSupported(device, weight);
      const activationOk = aliasSupported(device, activation);
      if (weightOk && activationOk) {
        const native =
          (device.nativeDtypes.includes(weight) || (weight === "FP4" && device.nativeDtypes.includes("MXFP4"))) &&
          (device.nativeDtypes.includes(activation) ||
            (activation === "FP4" && device.nativeDtypes.includes("MXFP4")));
        return {
          precision,
          status: native ? "native" : "fallback",
          note: native ? "设备原生支持" : "设备支持但非原生路径",
          measuredPrUs: null,
          measuredDtUs: null,
        };
      }
      if (fallbackAvailable(device, weight) || fallbackAvailable(device, activation)) {
        return {
          precision,
          status: "fallback",
          note: `${weight}/${activation} 不可用，回退到 FP8 或 BF16/FP16`,
          measuredPrUs: null,
          measuredDtUs: null,
        };
      }
      return {
        precision,
        status: "unsupported",
        note: `${weight}/${activation} 无执行路径`,
        measuredPrUs: null,
        measuredDtUs: null,
      };
    }),
  }));
}

export function matrixStats(rows: MatrixRow[]): Record<MatrixStatus, number> {
  const stats: Record<MatrixStatus, number> = {
    native: 0,
    fallback: 0,
    proxy: 0,
    unsupported: 0,
    na: 0,
  };
  for (const row of rows) for (const cell of row.cells) stats[cell.status]++;
  return stats;
}
