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

const visibleLayers = computed(() => {
  const total = layerCount.value;
  if (total <= 10) return Array.from({ length: total }, (_, index) => index);
  const head = Array.from({ length: 4 }, (_, index) => index);
  const tail = Array.from({ length: 4 }, (_, index) => total - 4 + index);
  return [...new Set([...head, -1, ...tail])];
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
  linear_attention: "Linear Attention (proxy)",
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
        <div class="node-flow">
          <button class="node" @click="ui.selectedLayer = -1">Input</button>
          <span class="arrow">→</span>
          <template v-for="layer in visibleLayers" :key="layer">
            <span v-if="layer === -1" class="sub">⋯ ×{{ layerCount - 8 }} ⋯</span>
            <button
              v-else
              class="node"
              :class="{ fused: ui.selectedLayer === layer }"
              @click="ui.selectedLayer = layer"
            >
              L{{ String(layer).padStart(2, "0") }}
              <span class="sub">S{{ stageOf(layer) }}</span>
            </button>
          </template>
          <span class="arrow">→</span>
          <button class="node" @click="ui.selectedLayer = -2">Output</button>
        </div>
        <div class="legend" style="margin-top: 8px">
          <span v-for="(layers, index) in stageMap" :key="index">
            <span class="dot" style="background: var(--blue)"></span>
            S{{ index }}: L{{ layers[0] }}–L{{ layers.at(-1) }}
          </span>
        </div>
        <div class="section-title">层组</div>
        <div class="chips">
          <span v-for="group in layerGroups" :key="group.start" class="chip" :title="`${group.attention} / ${group.ffn}`">
            L{{ group.start }}–L{{ group.end }} · {{ group.attention }}/{{ group.ffn }} ×{{ group.end - group.start + 1 }}
          </span>
        </div>
      </div>

      <div class="grid">
        <div class="card">
          <div class="card-head">
            <div>
              <h2>{{ ui.selectedLayer === -1 ? "Input" : ui.selectedLayer === -2 ? "Output" : `L${String(ui.selectedLayer).padStart(2, "0")}` }} · Block</h2>
              <div class="sub">{{ ui.phase === "P" ? "Prefill" : "Decode" }} · 点击节点查看算子账</div>
            </div>
            <span class="tag">{{ model?.ffn === "moe" ? "MoE" : "Dense" }} / {{ model?.attention }}</span>
          </div>
          <div v-if="ui.selectedLayer === -1">
            <div class="node-flow">
              <button v-for="op in inputOps" :key="op.id" class="node" @click="jump(op)">
                {{ label(op) }} · {{ fmtUs(op.durationS) }}
              </button>
              <span v-if="inputOps.length === 0" class="sub">Decode 没有 Input 节点。</span>
            </div>
          </div>
          <div v-else-if="ui.selectedLayer === -2">
            <div class="node-flow">
              <button v-for="op in outputOps" :key="op.id" class="node" @click="jump(op)">
                {{ label(op) }} · {{ fmtUs(op.durationS) }}
              </button>
            </div>
          </div>
          <div v-else>
            <div class="nodes">
              <div class="fuse">
                <template v-for="(op, index) in layerOps" :key="op.id">
                  <button
                    v-if="index < 2"
                    class="node"
                    :class="{ comm: isComm(op) }"
                    @click="jump(op)"
                  >
                    {{ label(op) }}<br /><span class="sub">{{ fmtUs(op.durationS) }}</span>
                  </button>
                </template>
              </div>
              <span class="arrow">→</span>
              <template v-for="(op, index) in layerOps" :key="`${op.id}-rest`">
                <template v-if="index >= 2">
                  <button class="node" :class="{ comm: isComm(op) }" @click="jump(op)">
                    {{ label(op) }}<br /><span class="sub">{{ fmtUs(op.durationS) }}</span>
                  </button>
                  <span v-if="index < layerOps.length - 1" class="arrow">→</span>
                </template>
              </template>
            </div>
            <div v-if="layerOps.length === 0" class="empty">
              {{ ui.phase === "D" ? "该层没有 Decode 节点（检查 PP stage）" : "该层没有节点" }}
            </div>
          </div>
          <div class="notice" style="margin-top: 10px">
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
