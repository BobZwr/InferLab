import type { ModelSpec } from "../schema/types";
import { hashObject } from "../schema/hash";
import { MODELS } from "./models";

const STORAGE_KEY = "llm-infer-estimator.custom-models.v1";

export interface ImportModelResult {
  model: ModelSpec;
  warnings: string[];
}

function numberField(source: Record<string, unknown>, keys: string[], fallback: number): number {
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return fallback;
}

function boolField(source: Record<string, unknown>, keys: string[], fallback: boolean): boolean {
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "boolean") return value;
  }
  return fallback;
}

export function importModelConfig(raw: unknown): ImportModelResult {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new Error("config.json 顶层必须是对象");
  }
  const root = raw as Record<string, unknown>;
  const text =
    typeof root.text_config === "object" && root.text_config !== null
      ? (root.text_config as Record<string, unknown>)
      : root;
  const warnings: string[] = [];
  const numLayers = numberField(text, ["num_hidden_layers", "num_layers"], 0);
  const hidden = numberField(text, ["hidden_size", "d_model"], 0);
  const qHeads = numberField(text, ["num_attention_heads", "n_head"], 0);
  if (numLayers <= 0) throw new Error("缺少 num_hidden_layers");
  if (hidden <= 0) throw new Error("缺少 hidden_size");
  if (qHeads <= 0) throw new Error("缺少 num_attention_heads");
  const headDim = numberField(text, ["head_dim"], Math.floor(hidden / qHeads));
  const kvHeads = numberField(text, ["num_key_value_heads", "num_kv_heads"], qHeads);
  const intermediate = numberField(text, ["intermediate_size", "ffn_hidden_size"], hidden * 4);
  const vocab = numberField(text, ["vocab_size"], 32000);
  const experts = numberField(text, ["n_routed_experts", "num_experts", "num_local_experts"], 0);
  const topK = numberField(text, ["num_experts_per_tok", "moe_topk"], experts > 0 ? 2 : 0);
  const sharedExperts = numberField(text, ["n_shared_experts", "num_shared_experts"], 0);
  const moeIntermediate = numberField(text, ["moe_intermediate_size"], intermediate);
  const kvLoraRank = numberField(text, ["kv_lora_rank"], 0);
  const qLoraRank = numberField(text, ["q_lora_rank"], 0);
  const ropeDim = numberField(text, ["qk_rope_head_dim"], Math.max(1, Math.floor(headDim / 2)));
  if (text.head_dim === undefined) {
    warnings.push(`未显式提供 head_dim，按 hidden/q_heads=${headDim} 推断；需核对配置。`);
  }
  if (kvHeads > qHeads) warnings.push("num_key_value_heads 大于 Q 头数；需检查配置。");
  if (experts > 0 && topK > experts) warnings.push("topK 大于专家数；已按专家数截断。");
  const layerTypesRaw = text.layer_types ?? text.mlp_layer_types;
  let layerTypes: Array<"dense" | "moe">;
  if (Array.isArray(layerTypesRaw) && layerTypesRaw.length > 0) {
    layerTypes = Array.from({ length: numLayers }, (_, index) => {
      const value = String(layerTypesRaw[index] ?? layerTypesRaw.at(-1) ?? "dense").toLowerCase();
      return value.includes("moe") || value.includes("expert") ? "moe" : "dense";
    });
  } else {
    const firstDense = numberField(text, ["first_k_dense_replace"], 0);
    layerTypes = Array.from({ length: numLayers }, (_, index) =>
      experts > 0 && index >= firstDense ? "moe" : "dense",
    );
  }
  const attention: ModelSpec["attention"] =
    kvLoraRank > 0 ? "MLA" : kvHeads === 1 ? "MQA" : kvHeads < qHeads ? "GQA" : "MHA";
  const id = `custom-${hashObject({ numLayers, hidden, qHeads, kvHeads, headDim, vocab, experts, topK }).slice(0, 10)}`;
  const name =
    typeof text._name_or_path === "string"
      ? text._name_or_path.split("/").at(-1) ?? id
      : typeof text.model_type === "string"
        ? text.model_type
        : id;
  const model: ModelSpec = {
    id,
    name: `导入 · ${name}`,
    revision: "imported-config",
    family: "Imported",
    source: "用户导入 config.json",
    license: "unknown",
    verified: false,
    support: "partial",
    numLayers,
    hidden,
    qHeads,
    kvHeads,
    headDim,
    intermediate,
    vocab,
    tieEmbedding: boolField(text, ["tie_word_embeddings"], false),
    norm: "RMSNorm",
    activation: "SwiGLU",
    attention,
    ffn: experts > 0 ? "moe" : "dense",
    layerTypes,
    experts,
    topK: Math.min(topK, experts || topK),
    sharedExperts,
    moeIntermediate,
    window: numberField(text, ["sliding_window"], 0) > 0 ? numberField(text, ["sliding_window"], 0) : null,
    mla:
      attention === "MLA"
        ? {
            kvLoraRank,
            qLoraRank: qLoraRank || hidden,
            ropeDim,
          }
        : null,
    notes: [
      "从 config.json 解析；未执行 auto_map 或远程代码。",
      "导入字段未经真实权重与框架支持核验，状态为 partial。",
    ],
  };
  return { model, warnings };
}

export function registerCustomModel(model: ModelSpec): void {
  MODELS[model.id] = model;
  saveCustomModels();
}

export function loadCustomModels(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (typeof item === "object" && item !== null && typeof (item as ModelSpec).id === "string") {
        MODELS[(item as ModelSpec).id] = item as ModelSpec;
      }
    }
  } catch {
    // Ignore corrupt local storage and keep built-in assets.
  }
}

export function saveCustomModels(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const custom = Object.values(MODELS).filter((model) => model.id.startsWith("custom-"));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(custom));
  } catch {
    // Storage may be unavailable; models stay in memory.
  }
}
