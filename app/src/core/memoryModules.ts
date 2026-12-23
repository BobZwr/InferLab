import type { Candidate, ModelSpec } from "../schema/types";

function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes)) return "—";
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)} MiB`;
  if (bytes >= 2 ** 10) return `${(bytes / 2 ** 10).toFixed(1)} KiB`;
  return `${bytes.toFixed(0)} B`;
}

export interface MemoryModuleRow {
  id: string;
  label: string;
  capacityBytes: number;
  readBytes: number;
  detail: string;
}

const ATTENTION_KINDS = new Set([
  "q_proj",
  "kv_proj",
  "rope",
  "qk_norm",
  "attn_gate",
  "mla_q_down",
  "mla_q_up",
  "mla_kv_down",
  "wq_a",
  "wq_b",
  "wkv",
  "wo_a",
  "wo_b",
  "compressor_wkv",
  "compressor_wgate",
  "compressor_wkv_r1",
  "indexer_wq_b",
  "indexer_weights_proj",
  "indexer_attn",
  "indexer_wk",
  "indexer_qk_proj",
  "indexer_norm",
  "indexer_score",
  "indexer_topk",
  "attention",
  "attention_gqa",
  "attention_mla",
  "attention_csa_window",
  "attention_csa_comp",
  "dspark_attention",
  "dspark_main_wkv",
]);
const MOE_KINDS = new Set([
  "router",
  "topk",
  "dispatch",
  "moe_dispatch",
  "grouped_gate_up",
  "grouped_swiglu",
  "grouped_down",
  "moe_combine",
  "combine",
  "shared_gate_up",
  "shared_swiglu",
  "shared_down",
  "gate_up",
  "swiglu",
  "down",
  "dspark_grouped_gate_up",
  "dspark_grouped_down",
]);
const HEAD_KINDS = new Set([
  "tokenizer",
  "embedding",
  "lm_head",
  "lm_head_allgather",
  "sampler",
  "final_norm",
]);

function isAttentionKind(kind: string): boolean {
  return kind.includes("attention") || ATTENTION_KINDS.has(kind);
}

function isMoeKind(kind: string): boolean {
  return (
    kind.includes("moe") ||
    kind.startsWith("grouped_") ||
    kind.startsWith("shared_") ||
    MOE_KINDS.has(kind)
  );
}

function moduleOfOp(op: Candidate["opCosts"][number], model: ModelSpec): string {
  if (op.layer >= model.numLayers && !op.id.includes("hc_mixer")) return "mtp";
  if (op.opClass === "host") {
    return op.kind === "ple_ngram_lookup" ? "host" : "engram";
  }
  if (op.layer < 0 || HEAD_KINDS.has(op.kind)) return "embedding";
  if (op.kind === "kv_write") return "kv";
  if (
    (op.kind === "linear_attention" && op.formulaId === "vector.linear_recurrent.v1") ||
    op.kind === "linear_conv" ||
    op.kind === "ple_conv"
  ) {
    return "linear_state";
  }
  if (op.kind.startsWith("linear_")) return "linear";
  if (isAttentionKind(op.kind)) return "attention";
  if (isMoeKind(op.kind)) return "moe";
  if (op.kind.startsWith("engram_") || op.kind.startsWith("ple_")) return "engram";
  return "other";
}

/**
 * Per-model-module capacity vs decode-step HBM traffic.
 * Capacity combines per-card weight modules (from MemoryBreakdown) with KV,
 * linear state and Host table capacity; read/traffic is reconstructed from the
 * decode op ledger and attributed to the same model modules.
 */
export function buildMemoryModuleRows(candidate: Candidate, model: ModelSpec): MemoryModuleRow[] {
  const m = candidate.peakBreakdown;
  if (!m) return [];
  const decodeOps = candidate.opCosts.filter((op) => op.phase === "D");
  const read: Record<string, number> = {};
  const addRead = (id: string, bytes: number) => {
    if (!Number.isFinite(bytes) || bytes <= 0) return;
    read[id] = (read[id] ?? 0) + bytes;
  };

  for (const op of decodeOps) {
    const hbm = Math.max(0, op.hbmBytes);
    const moduleId = moduleOfOp(op, model);
    if (op.opClass === "host") {
      const bytes = Number(op.shape.bytes ?? 0);
      addRead(moduleId, Number.isFinite(bytes) ? Math.max(0, bytes) : 0);
      continue;
    }
    if (op.opClass === "attention") {
      const kv = Math.min(hbm, Math.max(0, Number(op.inputs.kvBytes ?? 0)));
      addRead("kv", kv);
      addRead(moduleId, hbm - kv);
    } else {
      addRead(moduleId, hbm);
    }
  }

  const weights = m.weightModules ?? {};
  const rows: MemoryModuleRow[] = [];
  const pushWeightModule = (
    id: string,
    label: string,
    detail: string,
  ) => {
    const capacity = weights[id] ?? 0;
    const readBytes = read[id] ?? 0;
    if (capacity <= 0 && readBytes <= 0) return;
    rows.push({ id, label, capacityBytes: capacity, readBytes, detail });
  };

  pushWeightModule(
    "attention",
    "Attention",
    "全注意力 / MLA / CSA2 投影、O-LoRA、compressor、indexer 权重；Read 为这些算子 HBM 流量（KV 读取单列）",
  );
  pushWeightModule(
    "linear",
    "GDN / Linear",
    "GDN 线性注意力投影（qkv/z/a/b/conv/out）与 norm 权重；Read 为线性层投影/门控算子流量",
  );
  pushWeightModule(
    "moe",
    "MoE / FFN",
    "路由专家 + 共享专家 + router（或 dense FFN）权重；Read 为 MoE/FFN 算子 HBM 流量",
  );
  pushWeightModule(
    "embedding",
    "Embedding / Head",
    "Token embedding 与 LM head / sampler 权重；Read 为输出头与采样相关 HBM 流量",
  );
  pushWeightModule(
    "mtp",
    "MTP / DSpark",
    "MTP 层或 DSpark 3 阶段草稿头权重；Read 为草稿层算子 HBM 流量（含草稿 KV 读取）",
  );
  pushWeightModule(
    "vision",
    "Vision",
    "视觉塔权重（prefill-only；decode Read 为 0）",
  );
  pushWeightModule(
    "engram",
    "Engram / PLE",
    "Engram 表/wkv/gate 或 Qwen4 PLE 投影/norm/conv 权重；Read 为查表与相关算子流量",
  );
  pushWeightModule(
    "other",
    "Norm / HC / Other",
    "层 Norm、hyper-connection、残差及其他未归入上述模块的权重；Read 为对应算子流量",
  );

  rows.push({
    id: "kv",
    label: "KV Cache",
    capacityBytes: m.kvBytes,
    readBytes: read.kv ?? 0,
    detail:
      m.kvWindowBytes + m.kvDraftWindowBytes + m.kvHashStateBytes > 0
        ? `持久 ${fmtBytes(m.kvPersistentBytes)} · 窗口 ${fmtBytes(m.kvWindowBytes)} · 草稿窗 ${fmtBytes(m.kvDraftWindowBytes)} · Hash ${fmtBytes(m.kvHashStateBytes)}；Read 含 Attention KV 读取与 KV 写入`
        : "KV cache（含 MTP full-attention 层）；Read 含 Attention KV 读取与 KV 写入",
  });
  if (m.linearStateBytes > 0 || (read.linear_state ?? 0) > 0) {
    rows.push({
      id: "linear_state",
      label: "Linear State",
      capacityBytes: m.linearStateBytes,
      readBytes: read.linear_state ?? 0,
      detail:
        "GDN recurrent state + conv state（含 Qwen4 PLE conv state）；Read 为状态算子 HBM 流量",
    });
  }
  if (m.hostWeightBytes > 0 || (read.host ?? 0) > 0) {
    rows.push({
      id: "host",
      label: "Host 表",
      capacityBytes: m.hostWeightBytes,
      readBytes: read.host ?? 0,
      detail: "Host/CPU offload 表容量（如 Qwen4 PLE n-gram）；Read 为查表 Host 读取",
    });
  }
  return rows;
}
