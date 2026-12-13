import type { DType, ModelPrecisionOption, ModelSpec } from "../schema/types";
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

function objectField(source: Record<string, unknown>, key: string): Record<string, unknown> | null {
  const value = source[key];
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function numberArrayField(source: Record<string, unknown>, key: string): number[] {
  const value = source[key];
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is number => typeof item === "number" && Number.isFinite(item));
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
  const maxContext = numberField(text, ["max_position_embeddings", "max_context"], 0);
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
  if (text.intermediate_size === undefined && text.ffn_hidden_size === undefined) {
    warnings.push(`未显式提供 intermediate_size，按 hidden×4=${intermediate} 推断；需核对配置。`);
  }
  if (text.vocab_size === undefined) {
    warnings.push(`未显式提供 vocab_size，按 ${vocab} 占位；需核对 tokenizer。`);
  }
  if (text.num_key_value_heads === undefined && text.num_kv_heads === undefined) {
    warnings.push(`未显式提供 num_key_value_heads，按 MHA（${kvHeads}）推断；需核对配置。`);
  }
  if (kvHeads > qHeads) warnings.push("num_key_value_heads 大于 Q 头数；需检查配置。");
  if (experts > 0 && topK > experts) warnings.push("topK 大于专家数；已按专家数截断。");
  const layerKindsRaw = Array.isArray(text.layer_types) ? text.layer_types : null;
  const hasAttentionKinds =
    layerKindsRaw?.some((item) => /linear|full_attention|sliding_attention/.test(String(item))) ??
    false;
  const ffnTypesRaw = Array.isArray(text.mlp_layer_types)
    ? text.mlp_layer_types
    : hasAttentionKinds
      ? null
      : layerKindsRaw;
  let layerTypes: Array<"dense" | "moe">;
  if (ffnTypesRaw && ffnTypesRaw.length > 0) {
    layerTypes = Array.from({ length: numLayers }, (_, index) => {
      const value = String(ffnTypesRaw[index] ?? ffnTypesRaw.at(-1) ?? "dense").toLowerCase();
      return value.includes("moe") || value.includes("expert") ? "moe" : "dense";
    });
  } else {
    const firstDense = numberField(text, ["first_k_dense_replace"], 0);
    layerTypes = Array.from({ length: numLayers }, (_, index) =>
      experts > 0 && index >= firstDense ? "moe" : "dense",
    );
  }
  let attentionLayerTypes: Array<"full" | "linear"> | undefined;
  if (hasAttentionKinds && layerKindsRaw) {
    attentionLayerTypes = Array.from({ length: numLayers }, (_, index) =>
      String(layerKindsRaw[index] ?? layerKindsRaw.at(-1) ?? "full").toLowerCase().includes("linear")
        ? "linear"
        : "full",
    );
  } else {
    const interval = numberField(text, ["full_attention_interval"], 0);
    if (interval > 0) {
      attentionLayerTypes = Array.from({ length: numLayers }, (_, index) =>
        (index + 1) % interval === 0 ? "full" : "linear",
      );
    }
  }
  const qGate = boolField(text, ["attn_output_gate"], false);
  const linearAttention =
    attentionLayerTypes?.includes("linear")
      ? {
          numKeyHeads: numberField(text, ["linear_num_key_heads", "linear_key_heads"], qHeads),
          numValueHeads: numberField(text, ["linear_num_value_heads", "linear_value_heads"], qHeads),
          keyHeadDim: numberField(text, ["linear_key_head_dim"], headDim),
          valueHeadDim: numberField(text, ["linear_value_head_dim"], headDim),
          convKernel: numberField(text, ["linear_conv_kernel_dim"], 4),
        }
      : undefined;
  const visionRaw = objectField(root, "vision_config");
  const vision = visionRaw
    ? {
        layers: numberField(visionRaw, ["num_hidden_layers", "depth"], 0),
        hidden: numberField(visionRaw, ["hidden_size"], 0),
        heads: numberField(visionRaw, ["num_heads", "num_attention_heads"], 0),
        intermediate: numberField(visionRaw, ["intermediate_size"], 0),
        patchSize: numberField(visionRaw, ["patch_size"], 0),
      }
    : undefined;
  const engramIds = numberArrayField(text, "engram_layer_ids");
  const engramEmbeddings = numberArrayField(text, "engram_num_embeddings");
  const engram =
    engramIds.length > 0
      ? {
          layerIds: engramIds,
          maxNgram: numberField(text, ["engram_max_ngram_size"], 0),
          numEmbeddings: engramEmbeddings,
          headDim: numberField(text, ["engram_head_dim"], 0),
        }
      : undefined;
  const indexerHeads = numberField(text, ["index_n_heads", "indexer_n_heads"], 0);
  const sparseAttention =
    indexerHeads > 0
      ? {
          indexerHeads,
          indexerHeadDim: numberField(text, ["index_head_dim", "indexer_head_dim"], 0),
          topK: numberField(text, ["index_topk", "indexer_top_k"], 0),
          compressRatios: numberArrayField(text, "compress_ratios"),
        }
      : undefined;
  const mtpLayers = numberField(text, ["num_nextn_predict_layers", "mtp_num_hidden_layers"], 0);
  const norm = numberField(text, ["layer_norm_eps"], 0) > 0 ? "LayerNorm" : "RMSNorm";
  const hiddenAct = String(text.hidden_act ?? text.activation ?? "silu").toLowerCase();
  const activation = hiddenAct.includes("gelu") ? "GELU" : "SwiGLU";
  const quantizationRaw =
    objectField(root, "quantization_config") ?? objectField(text, "quantization_config");
  let precisionOptions: ModelPrecisionOption[] | undefined;
  if (quantizationRaw) {
    const method = String(quantizationRaw.quant_method ?? "").toLowerCase();
    const expertRaw = String(quantizationRaw.expert_dtype ?? "").toLowerCase();
    const kvRaw = String(quantizationRaw.kv_cache_dtype ?? "").toLowerCase();
    const weight: DType = method.includes("fp8")
      ? "FP8"
      : method.includes("int8")
        ? "INT8"
        : "BF16";
    const expert: DType = expertRaw.includes("fp4") ? "FP4" : weight;
    const kv: DType = kvRaw.includes("fp4") ? "FP4" : kvRaw.includes("fp8") ? "FP8" : "BF16";
    precisionOptions = [
      {
        id: "config-quantization",
        label: `config 量化（${weight}${expert !== weight ? ` + experts ${expert}` : ""}）`,
        description: `config.json quantization_config：method=${method || "unknown"}、expert=${expertRaw || "n/a"}、kv=${kvRaw || "n/a"}。`,
        precision: { w: weight, a: weight, q: weight, kv, linear: weight, expert },
      },
    ];
    warnings.push("量化方案只按 quantization_config 显式字段映射；未写出的 KV/专家精度按 BF16/权重回退。");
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
    maxContext: maxContext > 0 ? maxContext : undefined,
    qGate,
    intermediate,
    vocab,
    tieEmbedding: boolField(text, ["tie_word_embeddings"], false),
    norm,
    activation,
    attention,
    attentionLayerTypes,
    linearAttention,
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
    vision,
    engram,
    sparseAttention,
    mtpLayers: mtpLayers > 0 ? mtpLayers : undefined,
    precisionOptions,
    notes: [
      "从 config.json 解析；未执行 auto_map 或远程代码。",
      "导入字段未经真实权重与框架支持核验，状态为 partial。",
      ...(attentionLayerTypes ? [`注意力层型：${attentionLayerTypes.filter((v) => v === "full").length} full / ${attentionLayerTypes.filter((v) => v === "linear").length} linear。`] : []),
      ...(vision ? ["识别到 vision_config；视觉塔成本尚未接入主账。"] : []),
      ...(engram ? ["识别到 Engram 配置；Host DDR 查表成本尚未接入主账。"] : []),
      ...(sparseAttention ? ["识别到稀疏注意力/Indexer 参数；当前按 dense attention 计，未计 Indexer。"] : []),
      ...(mtpLayers > 0 ? [`识别到 ${mtpLayers} 层 MTP；投机解码成本尚未接入主账。`] : []),
    ],
  };
  return { model, warnings };
}

export function registerCustomModel(model: ModelSpec): void {
  MODELS[model.id] = model;
  saveCustomModels();
}

export function removeCustomModel(id: string): boolean {
  if (!id.startsWith("custom-") || !MODELS[id]) return false;
  delete MODELS[id];
  saveCustomModels();
  return true;
}

export function loadCustomModels(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (typeof item !== "object" || item === null) continue;
      const model = item as Partial<ModelSpec>;
      if (
        typeof model.id !== "string" ||
        !model.id.startsWith("custom-") ||
        typeof model.numLayers !== "number" ||
        model.numLayers <= 0 ||
        typeof model.hidden !== "number" ||
        model.hidden <= 0 ||
        !Array.isArray(model.layerTypes)
      ) {
        continue;
      }
      MODELS[model.id] = model as ModelSpec;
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
