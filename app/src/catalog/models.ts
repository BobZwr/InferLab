import type { ModelSpec } from "../schema/types";
import deepseek from "./configs/deepseek-v4.1-flash.json";
import qwen35_27b from "./configs/qwen3.5-27b.json";
import qwen35_35b from "./configs/qwen3.5-35b-a3b.json";
import qwen35_397b from "./configs/qwen3.5-397b-a17b.json";
import qwen4 from "./configs/qwen4-35b-a3b.json";

const noMla = null;

const TOY_MODELS: Record<string, ModelSpec> = {
  "toy-dense-v1": {
    id: "toy-dense-v1",
    name: "Toy Dense 2L",
    revision: "synthetic-1",
    family: "Toy",
    source: "tests/fixtures/smoke.json 合成资产",
    license: "synthetic",
    verified: false,
    support: "synthetic",
    numLayers: 2,
    hidden: 128,
    qHeads: 4,
    kvHeads: 2,
    headDim: 32,
    intermediate: 256,
    vocab: 1024,
    tieEmbedding: true,
    norm: "RMSNorm",
    activation: "SwiGLU",
    attention: "GQA",
    ffn: "dense",
    layerTypes: ["dense", "dense"],
    experts: 0,
    topK: 0,
    sharedExperts: 0,
    moeIntermediate: 0,
    window: null,
    mla: noMla,
    notes: ["toy fixture 联调基准；仅用于验证计算闭环。"],
  },
  "toy-moe-v1": {
    id: "toy-moe-v1",
    name: "Toy MoE 4L",
    revision: "synthetic-1",
    family: "Toy",
    source: "合成 MoE 夹具",
    license: "synthetic",
    verified: false,
    support: "synthetic",
    numLayers: 4,
    hidden: 256,
    qHeads: 8,
    kvHeads: 2,
    headDim: 32,
    intermediate: 512,
    vocab: 2048,
    tieEmbedding: true,
    norm: "RMSNorm",
    activation: "SwiGLU",
    attention: "GQA",
    ffn: "moe",
    layerTypes: ["dense", "moe", "moe", "moe"],
    experts: 8,
    topK: 2,
    sharedExperts: 1,
    moeIntermediate: 256,
    window: null,
    mla: noMla,
    notes: ["首层 dense 用于验证混合层序；其余层为 8 专家 top-2 + 1 共享专家。"],
  },
  "toy-mla-moe-v1": {
    id: "toy-mla-moe-v1",
    name: "Toy MLA MoE 4L",
    revision: "synthetic-1",
    family: "Toy",
    source: "合成 MLA + MoE 夹具",
    license: "synthetic",
    verified: false,
    support: "synthetic",
    numLayers: 4,
    hidden: 256,
    qHeads: 8,
    kvHeads: 1,
    headDim: 64,
    intermediate: 512,
    vocab: 2048,
    tieEmbedding: true,
    norm: "RMSNorm",
    activation: "SwiGLU",
    attention: "MLA",
    ffn: "moe",
    layerTypes: ["dense", "moe", "moe", "moe"],
    experts: 8,
    topK: 2,
    sharedExperts: 1,
    moeIntermediate: 256,
    window: null,
    mla: { kvLoraRank: 64, qLoraRank: 128, ropeDim: 16 },
    notes: ["MLA 采用吸收路径的简化成本；压缩缓存不按完整 KV 重复计费。"],
  },
};

const REAL_MODELS = [
  deepseek,
  qwen35_27b,
  qwen35_35b,
  qwen35_397b,
  qwen4,
] as unknown as ModelSpec[];

const REAL_BY_ID = Object.fromEntries(REAL_MODELS.map((model) => [model.id, model])) as Record<
  string,
  ModelSpec
>;

export const MODELS: Record<string, ModelSpec> = {
  ...TOY_MODELS,
  ...REAL_BY_ID,
};

export interface PendingModel {
  id: string;
  name: string;
  source: string;
  reason: string;
  notes: string[];
}

export const PENDING_MODELS: PendingModel[] = [
  {
    id: "qwen3.8-flash",
    name: "Qwen3.8-Flash",
    source: "https://www.qianwenai.com/models",
    reason: "公开 config.json 未取得（ModelScope 404）",
    notes: ["公开页面只确认 1M 上下文；层数、头数、专家结构未知，未进入可估算目录。"],
  },
  {
    id: "qwen3.8-max",
    name: "Qwen3.8-Max",
    source: "https://www.qianwenai.com/models",
    reason: "公开 config.json 未取得（ModelScope 404）",
    notes: ["公开报道为 2.4T MoE 旗舰；缺完整架构字段，不伪造参数。"],
  },
];

export function getModel(id: string): ModelSpec | undefined {
  return MODELS[id];
}

const LATEST_MODEL_IDS = new Set([
  "deepseek-v4.1-flash",
  "qwen3.5-27b",
  "qwen3.5-35b-a3b",
  "qwen3.5-397b-a17b",
  "qwen4-35b-a3b",
]);

export function listModels(): ModelSpec[] {
  return Object.values(MODELS)
    .filter((model) => LATEST_MODEL_IDS.has(model.id) || model.id.startsWith("custom-"))
    .sort((a, b) => a.name.localeCompare(b.name));
}
