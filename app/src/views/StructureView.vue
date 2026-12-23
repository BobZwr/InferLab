<script setup lang="ts">
import { computed } from "vue";
import { useRouter } from "vue-router";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getModel } from "../catalog";
import { attentionKindAt, layerKindAt } from "../core/ir/compile";
import { splitLayers } from "../core/placement/ranks";
import { fmtBytes, fmtUs, formatShape } from "../ui/format";
import type { OpCost } from "../schema/types";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const router = useRouter();

const selected = computed(() => run.selectedCandidate);
const model = computed(() => getModel(scenario.snapshot.modelId));
const layerCount = computed(() => model.value?.numLayers ?? 0);
const stageMap = computed(() =>
  splitLayers(
    layerCount.value,
    selected.value?.plan.parallel.pp ?? scenario.snapshot.parallel.pp,
  ),
);
const multiStage = computed(() => stageMap.value.length > 1);

type RailItem =
  | { kind: "layer"; layer: number }
  | { kind: "gap"; from: number; to: number };

const layerRail = computed<RailItem[]>(() => {
  const total = layerCount.value;
  const items: RailItem[] = [];
  if (total <= 8) {
    for (let layer = 0; layer < total; layer++) items.push({ kind: "layer", layer });
    return items;
  }
  for (let layer = 0; layer < 4; layer++) items.push({ kind: "layer", layer });
  items.push({ kind: "gap", from: 4, to: total - 5 });
  for (let layer = total - 4; layer < total; layer++) items.push({ kind: "layer", layer });
  return items;
});

const layerGroups = computed(() => {
  const spec = model.value;
  if (!spec) return [];
  const groups: Array<{
    start: number;
    end: number;
    attention: string;
    ffn: string;
    window: number | null;
  }> = [];
  for (let layer = 0; layer < spec.numLayers; layer++) {
    const attention = attentionKindAt(spec, layer);
    const ffn = layerKindAt(spec, layer);
    const window = spec.window;
    const last = groups.at(-1);
    if (
      last &&
      last.attention === attention &&
      last.ffn === ffn &&
      last.window === window &&
      last.end === layer - 1
    ) {
      last.end = layer;
    } else {
      groups.push({ start: layer, end: layer, attention, ffn, window });
    }
  }
  return groups;
});

function stageOf(layer: number): number {
  return stageMap.value.findIndex((layers) => layers.includes(layer));
}

const layerOps = computed(() => {
  const candidate = selected.value;
  if (!candidate) return [];
  const layer = ui.selectedLayer;
  return candidate.opCosts.filter(
    (op) => op.layer === layer && op.phase === ui.phase,
  );
});

const inputOps = computed(() =>
  selected.value?.opCosts.filter((op) => op.layer === -1 && op.phase === ui.phase) ?? [],
);
const outputOps = computed(() =>
  selected.value?.opCosts.filter((op) => op.layer === -2 && op.phase === ui.phase) ?? [],
);

const fusion = computed(() =>
  selected.value?.fusionSavings.filter((item) =>
    item.id.includes(`/L${String(ui.selectedLayer).padStart(2, "0")}/`),
  ) ?? [],
);

interface OpGroup {
  id: "attention" | "ffn";
  label: string;
  ops: OpCost[];
}

const opGroups = computed<OpGroup[]>(() => {
  const ops = layerOps.value;
  if (ops.length === 0) return [];
  const ffnStart = ops.findIndex((op) => op.kind === "router" || op.kind === "gate_up");
  const split = ffnStart < 0 ? ops.length : ffnStart;
  const groups: OpGroup[] = [];
  if (split > 0) {
    groups.push({
      id: "attention",
      label:
        model.value?.attention === "MLA"
          ? "Attention · MLA"
          : model.value?.attention === "GQA"
            ? "Attention · GQA"
            : "Attention",
      ops: ops.slice(0, split),
    });
  }
  if (split < ops.length) {
    groups.push({
      id: "ffn",
      label: model.value?.ffn === "moe" ? "MoE / FFN" : "Feed Forward",
      ops: ops.slice(split),
    });
  }
  return groups;
});

function totalDuration(ops: OpCost[]): number {
  return ops.reduce((sum, op) => sum + op.durationS, 0);
}

const layerTotalS = computed(() => totalDuration(layerOps.value));

const labels: Record<string, string> = {
  tokenizer: "Tokenizer",
  embedding: "Embedding",
  norm: "Norm",
  norm1: "RMSNorm ①",
  norm2: "RMSNorm ②",
  qkv: "QKV",
  q_proj: "Q 投影",
  kv_proj: "KV 投影",
  mla_q_down: "Q low-rank",
  mla_q_up: "Q up",
  mla_kv_down: "KV compress",
  rope: "RoPE",
  attention: "Attention",
  attention_gqa: "GQA Attention",
  attn_gate: "Attention gate",
  engram_lookup: "Engram lookup",
  linear_qkv: "Linear QKV",
  linear_z: "GDN Z 投影",
  linear_a: "GDN A 投影",
  linear_b: "GDN B 投影",
  linear_conv: "GDN Conv1d",
  linear_gating: "GDN Gating",
  linear_attention: "GDN Recurrent",
  linear_norm: "GDN RMSNormGated",
  qk_norm: "QK Norm",
  indexer_qk_proj: "Indexer QK 投影",
  indexer_norm: "Indexer Norm",
  indexer_score: "Indexer Score",
  indexer_topk: "Indexer TopK",
  hc_norm: "HC Norm",
  hc_mix_down: "HC Mix Down",
  hc_mix_act: "HC Mix Act",
  hc_mix_up: "HC Mix Up",
  hc_inject: "HC Inject",
  hc_combine: "HC Combine",
  ple_ngram_lookup: "PLE N-gram 查表",
  ple_key_proj: "PLE Key 投影",
  ple_value_proj: "PLE Value 投影",
  ple_norm: "PLE Norm",
  ple_gate: "PLE Gate",
  ple_conv: "PLE Conv1d",
  ple_add: "PLE Add",
  mtp_fc: "MTP FC",
  mtp_norm: "MTP Norm",
  wq_a: "CSA2 wq_a",
  wq_b: "CSA2 wq_b",
  wkv: "CSA2 wkv",
  wo_a: "CSA2 wo_a",
  wo_b: "CSA2 wo_b",
  compressor_wkv: "Compressor wkv",
  compressor_wgate: "Compressor wgate",
  compressor_wkv_r1: "Compressor wkv (r=1)",
  indexer_wq_b: "Indexer wq_b",
  indexer_weights_proj: "Indexer weights",
  indexer_attn: "Indexer Attn",
  indexer_wk: "Indexer wk",
  attention_csa_window: "CSA2 Window Attn",
  attention_csa_comp: "CSA2 Compressed Attn",
  engram_wkv: "Engram wkv",
  engram_gate: "Engram Gate",
  engram_gate_unrotate: "Engram Gate Unrotate",
  hc_pre: "HC pre-linear",
  dspark_main_proj: "DSpark main_proj",
  dspark_attention: "DSpark Attn",
  dspark_main_wkv: "DSpark main wkv",
  dspark_grouped_gate_up: "DSpark Grouped GateUp",
  dspark_grouped_down: "DSpark Grouped Down",
  dspark_head: "DSpark Head",
  dspark_markov: "DSpark Markov",
  dspark_confidence: "DSpark Confidence",
  attention_mla: "MLA Attention",
  kv_write: "KV write",
  o_proj: "O",
  tp_allreduce_1: "TP AllReduce ①",
  residual: "Residual",
  gate_up: "Gate+Up",
  swiglu: "SwiGLU",
  down: "Down",
  tp_allreduce_2: "TP AllReduce ②",
  router: "Router",
  topk: "TopK",
  moe_dispatch: "Dispatch",
  grouped_gate_up: "Grouped GateUp",
  grouped_swiglu: "Grouped SwiGLU",
  grouped_down: "Grouped Down",
  moe_combine: "Combine",
  shared_gate_up: "Shared GateUp",
  shared_swiglu: "Shared SwiGLU",
  shared_down: "Shared Down",
  final_norm: "Final Norm",
  lm_head: "LM Head",
  lm_head_allgather: "LM Head logits AllGather",
  sampler: "Sampler",
  pp_sendrecv: "PP Send/Recv",
  prefix_load: "Prefix load",
  dcp_merge: "DCP merge",
  pcp_exchange: "PCP exchange",
};

function label(op: OpCost): string {
  return labels[op.kind] ?? op.kind;
}

function jump(op: OpCost): void {
  ui.selectedOpId = op.id;
  ui.selectedLayer = op.layer;
  ui.phase = op.phase;
  router.push("/operators");
}

function isComm(op: OpCost): boolean {
  return op.opClass === "comm";
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>模型结构</h1>
        <div class="sub">
          {{ model?.name }} · {{ layerCount }} 层 · 原始层号与 PP stage 对照 ·
          {{ selected ? `${selected.opCosts.length} 个执行节点` : "未选择候选" }}
        </div>
      </div>
      <div class="page-actions">
        <div class="tabs">
          <button :class="{ on: ui.phase === 'P' }" @click="ui.phase = 'P'">Prefill</button>
          <button :class="{ on: ui.phase === 'D' }" @click="ui.phase = 'D'">Decode</button>
        </div>
        <button class="small" @click="$router.push('/operators')">算子分析 →</button>
      </div>
    </div>

    <div v-if="!selected" class="empty">先在总览选择一个候选。</div>
    <template v-else>
      <div class="card" style="margin-bottom: 16px">
        <div class="card-head">
          <div>
            <h2>层序</h2>
            <div class="sub">点击层号展开真实 Block；Input/Output 是独立节点。</div>
          </div>
          <span class="tag">{{ scenario.snapshot.parallel.pp }} 个 PP stage</span>
        </div>
        <div class="stage-rail">
          <button
            class="node edge-node"
            :class="{ fused: ui.selectedLayer === -1 }"
            @click="ui.selectedLayer = -1"
          >
            Input
          </button>
          <span class="rail-arrow">→</span>
          <template v-for="item in layerRail" :key="item.kind === 'layer' ? `L${item.layer}` : `gap-${item.from}`">
            <button
              v-if="item.kind === 'layer'"
              class="node rail-node"
              :class="{ fused: ui.selectedLayer === item.layer }"
              :title="`L${item.layer} · S${stageOf(item.layer)}`"
              @click="ui.selectedLayer = item.layer"
            >
              L{{ String(item.layer).padStart(2, "0") }}
              <span v-if="multiStage" class="rail-stage">S{{ stageOf(item.layer) }}</span>
            </button>
            <span v-else class="rail-gap" :title="`L${item.from}–L${item.to}，共 ${item.to - item.from + 1} 层`">
              L{{ item.from }}–L{{ item.to }}
              <span>{{ item.to - item.from + 1 }} 层</span>
            </span>
            <span class="rail-arrow">→</span>
          </template>
          <button
            class="node edge-node"
            :class="{ fused: ui.selectedLayer === -2 }"
            @click="ui.selectedLayer = -2"
          >
            Output
          </button>
        </div>
        <div class="stage-meta">
          <span v-for="(layers, index) in stageMap" :key="index">
            <span class="dot" style="background: var(--blue)"></span>
            S{{ index }} · L{{ layers[0] }}–L{{ layers.at(-1) }} · {{ layers.length }} 层
          </span>
        </div>
        <div class="section-title">层组</div>
        <div class="layer-group-list">
          <div v-for="group in layerGroups" :key="group.start" class="layer-group-row">
            <span class="layer-range">L{{ group.start }}–L{{ group.end }}</span>
            <span class="tag">{{ group.attention === "linear" ? "linear attention" : "full attention" }}</span>
            <span class="tag">{{ group.ffn }}</span>
            <span class="sub">×{{ group.end - group.start + 1 }} 层</span>
            <span v-if="group.window" class="tag muted">window {{ group.window }}</span>
          </div>
        </div>
      </div>

      <div class="grid">
        <div class="card">
          <div class="card-head">
            <div>
              <h2>{{ ui.selectedLayer === -1 ? "Input" : ui.selectedLayer === -2 ? "Output" : `L${String(ui.selectedLayer).padStart(2, "0")}` }} · Block</h2>
              <div class="sub">{{ ui.phase === "P" ? "Prefill" : "Decode" }} · 点击节点查看算子账</div>
            </div>
            <div class="row" style="gap: 6px">
              <span class="tag">{{ model?.ffn === "moe" ? "MoE" : "Dense" }} / {{ model?.attention }}</span>
              <span v-if="ui.selectedLayer >= 0" class="tag muted">{{ layerOps.length }} ops · {{ fmtUs(layerTotalS) }}</span>
            </div>
          </div>
          <div v-if="ui.selectedLayer === -1">
            <div class="op-grid">
              <button v-for="(op, index) in inputOps" :key="op.id" class="op-card" @click="jump(op)">
                <span class="op-index">{{ String(index + 1).padStart(2, "0") }}</span>
                <span class="op-name">{{ label(op) }}</span>
                <span class="op-time">{{ fmtUs(op.durationS) }}</span>
              </button>
            </div>
            <div v-if="inputOps.length === 0" class="empty">Decode 没有 Input 节点。</div>
          </div>
          <div v-else-if="ui.selectedLayer === -2">
            <div class="op-grid">
              <button v-for="(op, index) in outputOps" :key="op.id" class="op-card" @click="jump(op)">
                <span class="op-index">{{ String(index + 1).padStart(2, "0") }}</span>
                <span class="op-name">{{ label(op) }}</span>
                <span class="op-time">{{ fmtUs(op.durationS) }}</span>
              </button>
            </div>
          </div>
          <div v-else>
            <div v-if="opGroups.length" class="op-groups">
              <div v-for="group in opGroups" :key="group.id" class="op-group">
                <div class="op-group-head">
                  <span class="tag">{{ group.label }}</span>
                  <span class="sub">{{ group.ops.length }} 个节点 · {{ fmtUs(totalDuration(group.ops)) }}</span>
                </div>
                <div class="op-grid">
                  <button
                    v-for="(op, index) in group.ops"
                    :key="op.id"
                    class="op-card"
                    :class="{ comm: isComm(op) }"
                    :title="`${label(op)} · ${fmtUs(op.durationS)} · ${op.bound}`"
                    @click="jump(op)"
                  >
                    <span class="op-index">{{ String(index + 1).padStart(2, "0") }}</span>
                    <span class="op-name">{{ label(op) }}</span>
                    <span class="op-time">{{ fmtUs(op.durationS) }}</span>
                  </button>
                </div>
              </div>
            </div>
            <div v-else class="empty">
              {{ ui.phase === "D" ? "该层没有 Decode 节点（检查 PP stage）" : "该层没有节点" }}
            </div>
          </div>
          <div class="hint-line">
            融合只消除有证据的启动与激活往返；FLOPs 不变。绿色节点是通信，必须在算子里区分两次 TP AllReduce。
          </div>
        </div>

        <div class="card">
          <div class="card-head"><h2>融合机会</h2><span class="tag">{{ fusion.length }} 组</span></div>
          <div v-if="fusion.length === 0" class="empty">该层没有已登记的融合组。</div>
          <div v-else class="stack">
            <div v-for="item in fusion" :key="item.id" class="notice">
              <b>{{ item.id }}</b><br />
              省去启动 <b>{{ fmtUs(item.savedLaunchS) }}</b> · HBM <b>{{ fmtBytes(item.savedHbmBytes) }}</b> · L2
              <b>{{ fmtBytes(item.savedL2Bytes) }}</b><br />
              估算节省上限 <b>{{ fmtUs(item.savedS) }}</b>（{{ item.sourceIds.join(" + ") }}）<br />
              <span class="sub">{{ item.note }}</span>
            </div>
          </div>
          <div class="section-title">逐节点时间</div>
          <div class="scroll" style="max-height: 300px">
            <table>
              <thead><tr><th>节点</th><th>Shape</th><th>时间</th><th>瓶颈</th></tr></thead>
              <tbody>
                <tr v-for="op in layerOps" :key="op.id" data-clickable="true" @click="jump(op)">
                  <td>{{ label(op) }}</td>
                  <td>{{ formatShape(op.shape) }}</td>
                  <td>{{ fmtUs(op.durationS) }}</td>
                  <td><span class="tag muted">{{ op.bound }}</span></td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>
