<script setup lang="ts">
import { computed, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { getDevice, getModel, getTopology } from "../catalog";
import { buildPlacement, expertOwnership, groupMembers, rankOf, type RankCoord } from "../core/placement/ranks";
import { attentionKindAt, layerKindAt } from "../core/ir/compile";
import { resolvePrecision } from "../core/ir/shapes";
import { deviceMemoryLabel, fmtBytes } from "../ui/format";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const selected = computed(() => run.selectedCandidate);
const model = computed(() => getModel(scenario.snapshot.modelId));
const topology = computed(() => getTopology(selected.value?.plan.topologyId ?? scenario.snapshot.topologyId));

const placement = computed(() => {
  if (!selected.value || !model.value) return null;
  const modelSpec = model.value;
  const device = getDevice(selected.value.deviceId);
  const topo = topology.value;
  if (!device || !topo) return null;
  try {
    const precision = resolvePrecision(scenario.snapshot.precision, device);
    return buildPlacement(
      { ...scenario.snapshot, parallel: selected.value.plan.parallel },
      modelSpec,
      device,
      topo,
      precision,
    );
  } catch {
    return null;
  }
});

const coords = computed(() => {
  if (!selected.value) return [] as Array<RankCoord & { rank: number; ep: number; dcp: number }>;
  const parallel = selected.value.plan.parallel;
  const list: Array<RankCoord & { rank: number; ep: number; dcp: number }> = [];
  for (let pp = 0; pp < parallel.pp; pp++) {
    for (let dp = 0; dp < parallel.dp; dp++) {
      for (let cp = 0; cp < parallel.pcp; cp++) {
        for (let tp = 0; tp < parallel.tp; tp++) {
          list.push({
            tp,
            pp,
            dp,
            cp,
            rank: rankOf(parallel, { tp, pp, dp, cp }),
            ep: (dp * parallel.tp + tp) % parallel.ep,
            dcp: tp % parallel.dcp,
          });
        }
      }
    }
  }
  return list.sort((a, b) => a.rank - b.rank);
});

const shownCoords = computed(() => coords.value.slice(0, 128));

watch(
  () => selected.value?.id,
  () => {
    ui.selectedRank = 0;
  },
);

const selectedCoord = computed(
  () => coords.value.find((coord) => coord.rank === ui.selectedRank) ?? coords.value[0] ?? null,
);

const axisKeys = ["PP", "DP", "TP", "EP", "DCP"] as const;
const colors = ["#365ee9", "#06a390", "#965ed9", "#f0a044", "#cd5a87"];

function axisValue(coord: (typeof coords.value)[number]): number {
  switch (ui.axis) {
    case "PP":
      return coord.pp;
    case "DP":
      return coord.dp;
    case "TP":
      return coord.tp;
    case "EP":
      return coord.ep;
    case "DCP":
      return coord.dcp;
  }
}

function domainOf(rank: number): number {
  return topology.value ? Math.floor(rank / topology.value.cardsPerDomain) : 0;
}

const groups = computed(() => {
  if (!selected.value || !selectedCoord.value) return [];
  const parallel = selected.value.plan.parallel;
  const coord = selectedCoord.value;
  return [
    ["TP", groupMembers(parallel, "tp", coord).members, "AllReduce / Gather"],
    ["PP", groupMembers(parallel, "pp", coord).members, "Send / Recv"],
    ["DP", groupMembers(parallel, "dp", coord).members, "独立请求"],
    ["EP", groupMembers(parallel, "ep", coord).members, "Dispatch / Combine"],
    ["DCP", groupMembers(parallel, "dcp", coord).members, "部分注意力合并"],
    ["PCP", groupMembers(parallel, "pcp", coord).members, "KV 交换 / Ring Attention"],
  ] as Array<[string, number[], string]>;
});

const selectedExperts = computed(() => {
  if (!model.value || !selected.value || !selectedCoord.value) return [];
  return expertOwnership(
    model.value.experts,
    selected.value.plan.parallel.ep,
    selectedCoord.value.ep,
  );
});

const headRange = computed(() => {
  if (!model.value || !selected.value || !selectedCoord.value) return null;
  const parallel = selected.value.plan.parallel;
  const perRank = model.value.qHeads / parallel.tp;
  const start = selectedCoord.value.tp * perRank;
  return { start, end: start + perRank - 1, perRank };
});

const layerRows = computed(() => {
  if (!model.value || !placement.value) return [];
  const stageOf = new Map<number, number>();
  placement.value.layersPerStage.forEach((layers, stage) => {
    for (const layer of layers) stageOf.set(layer, stage);
  });
  return Array.from({ length: model.value.numLayers }, (_, layer) => ({
    layer,
    stage: stageOf.get(layer) ?? 0,
    attention: attentionKindAt(model.value!, layer),
    ffn: layerKindAt(model.value!, layer),
    window: model.value?.window ?? null,
  }));
});
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>并行策略</h1>
        <div class="sub">
          {{ selected ? `R${ui.selectedRank} · world ${selected.plan.usedCards} 卡 · ${topology?.cardsPerDomain ?? "—"} 卡/域` : "未选择候选" }}
          · 分组与真实 placement 同源
        </div>
      </div>
      <div class="page-actions">
        <div class="tabs">
          <button
            v-for="key in axisKeys"
            :key="key"
            :class="{ on: ui.axis === key }"
            @click="ui.axis = key"
          >
            {{ key }}
          </button>
        </div>
        <button class="small" @click="$router.push('/operators')">层内放置 →</button>
      </div>
    </div>

    <div v-if="!selected" class="empty">先在总览选择一个候选。</div>
    <div v-else-if="!placement" class="notice warn">当前并行组合无法构建 placement；回到总览查看拒绝原因。</div>
    <template v-else>
      <div class="card" style="margin-bottom: 16px">
        <div class="card-head">
          <div>
            <h2>卡级拓扑</h2>
            <div class="sub">域边框为 {{ topology?.cardsPerDomain }} 卡域；颜色按 {{ ui.axis }} 着色</div>
          </div>
          <div class="legend">
            <span v-for="(color, index) in colors.slice(0, 4)" :key="index">
              <span class="dot" :style="{ background: color }"></span>{{ ui.axis }} {{ index }}
            </span>
            <span v-if="selected.plan.usedCards > 128" class="tag warn">仅显示前 128 rank</span>
          </div>
        </div>
        <div
          v-for="domain in [...new Set(shownCoords.map((coord) => domainOf(coord.rank)))]"
          :key="domain"
          class="domain"
          style="margin-bottom: 10px"
        >
          <div class="sub" style="margin-bottom: 6px">互联域 {{ domain }}</div>
          <div class="rank-grid">
            <button
              v-for="coord in shownCoords.filter((item) => domainOf(item.rank) === domain)"
              :key="coord.rank"
              class="rank"
              :class="{ on: coord.rank === ui.selectedRank }"
              :style="{
                background: `color-mix(in srgb, ${colors[axisValue(coord) % colors.length]} 22%, var(--panel))`,
              }"
              @click="ui.selectedRank = coord.rank"
            >
              <b>R{{ coord.rank }}</b><br />
              <span class="sub">{{ ui.axis }}{{ axisValue(coord) }}</span>
            </button>
          </div>
        </div>
        <div class="sub">
          world = TP {{ selected.plan.parallel.tp }} × PP {{ selected.plan.parallel.pp }} × DP
          {{ selected.plan.parallel.dp }} × PCP {{ selected.plan.parallel.pcp }}；DCP/EP 复用已有 rank。
        </div>
      </div>

      <div class="grid">
        <div class="card">
          <div class="card-head"><h2>R{{ ui.selectedRank }} 通信组</h2><span class="tag">{{ selected.plan.parallel.tp }}/{{ selected.plan.parallel.pp }}/{{ selected.plan.parallel.dp }}</span></div>
          <div class="scroll">
            <table>
              <thead><tr><th>组</th><th>成员</th><th>操作</th></tr></thead>
              <tbody>
                <tr v-for="group in groups" :key="group[0]">
                  <td>{{ group[0] }}</td>
                  <td>{{ group[1].join(" ") }}</td>
                  <td>{{ group[2] }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div v-if="placement.notes.length" class="notice warn" style="margin-top: 10px">
            {{ placement.notes.join("；") }}
          </div>
        </div>

        <div class="card">
          <div class="card-head"><h2>层内放置</h2><span class="tag">{{ model?.attention }} / {{ model?.ffn }}</span></div>
          <dl class="kv-list">
            <dt>Q 头</dt><dd>{{ headRange ? `${headRange.start}–${headRange.end} / ${model?.qHeads}` : "—" }}</dd>
            <dt>KV 头</dt><dd>{{ placement.localKvHeads }} / rank · 复制 {{ placement.kvReplication }}×</dd>
            <dt>Stage</dt><dd>{{ selectedCoord?.pp }} · 层 {{ placement.layersPerStage[selectedCoord?.pp ?? 0]?.join(", ") }}</dd>
            <dt>EP rank</dt><dd>{{ selectedCoord?.ep }}</dd>
            <dt>本地专家</dt><dd>{{ selectedExperts.length ? selectedExperts.join(", ") : "无（稠密）" }}</dd>
            <dt>DCP rank</dt><dd>{{ selectedCoord?.dcp }}</dd>
          </dl>
          <div class="section-title">层序</div>
          <div class="stack">
            <div v-for="(layers, stage) in placement.layersPerStage" :key="stage" class="row">
              <span class="tag">S{{ stage }}</span>
              <span class="sub">L{{ layers[0] }}–L{{ layers.at(-1) }}</span>
            </div>
          </div>
          <div class="section-title">显存</div>
          <div class="sub">当前候选峰值 {{ fmtBytes(selected.peakBytes) }} / {{ deviceMemoryLabel(placement.device) }}</div>
        </div>

        <div class="card">
          <div class="card-head"><h2>逐层并行落位</h2><span class="tag">{{ layerRows.length }} 层</span></div>
          <div class="scroll" style="max-height: 320px">
            <table>
              <thead><tr><th>层</th><th>PP</th><th>Attention</th><th>FFN</th><th>窗口</th></tr></thead>
              <tbody>
                <tr v-for="row in layerRows" :key="row.layer">
                  <td class="mono">L{{ row.layer }}</td>
                  <td>S{{ row.stage }}</td>
                  <td>{{ row.attention === "linear" ? "linear" : "full" }}</td>
                  <td>{{ row.ffn }}</td>
                  <td>{{ row.window ?? "—" }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="sub" style="margin-top: 8px">
            TP {{ selected.plan.parallel.tp }} · EP {{ selected.plan.parallel.ep }} · DCP {{ selected.plan.parallel.dcp }}；逐层类型来自模型 config。
          </div>
        </div>
      </div>
    </template>
  </div>
</template>
