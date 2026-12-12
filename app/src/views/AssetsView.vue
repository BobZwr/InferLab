<script setup lang="ts">
import { computed, ref } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { importModelConfig, registerCustomModel, type ImportModelResult } from "../catalog/custom";
import { registerEfficiency } from "../catalog/profiles";
import { deviceMemoryLabel } from "../ui/format";
import type { EfficiencyProfile, Scene } from "../schema/types";
import { downloadJson } from "../export/report";
import { PENDING_MODELS, SCENARIO_PRESETS, buildPreset, createRealScene } from "../catalog";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();
const preview = ref<ImportModelResult | null>(null);
const configError = ref("");
const fileName = ref("");
const efficiencyPreview = ref<EfficiencyProfile | null>(null);
const efficiencyError = ref("");
const efficiencyFile = ref("");

const models = computed(() => scenario.models);
const customModels = computed(() => models.value.filter((model) => model.id.startsWith("custom-")));
const calibrationSummary = computed(() => {
  const devices = scenario.devices;
  const counts = { datasheet: 0, estimated: 0, measured: 0, none: 0 };
  let assumed = 0;
  for (const device of devices) {
    const status = device.calibration?.status;
    if (status === "datasheet" || status === "estimated" || status === "measured") counts[status]++;
    else counts.none++;
    if (device.calibration?.efficiencyStatus !== "measured") assumed++;
  }
  return { ...counts, assumed };
});

async function importConfig(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  configError.value = "";
  preview.value = null;
  try {
    const text = await file.text();
    const raw = JSON.parse(text) as unknown;
    preview.value = importModelConfig(raw);
    fileName.value = file.name;
  } catch (error) {
    configError.value = error instanceof Error ? error.message : String(error);
  }
}

function usePreview(): void {
  if (!preview.value) return;
  registerCustomModel(preview.value.model);
  scenario.refreshCatalog();
  const ok = scenario.apply({ ...scenario.draft, modelId: preview.value.model.id });
  if (!ok) {
    ui.toast(scenario.lastError ?? "场景校验失败");
    return;
  }
  preview.value = null;
  fileName.value = "";
  ui.toast("自定义模型已注册；检查层序与精度后重新运行");
  run.startScan(scenario.snapshot);
}

function usePreset(id: (typeof SCENARIO_PRESETS)[number]["id"]): void {
  const next = buildPreset(id, createRealScene());
  if (scenario.apply(next)) {
    ui.toast(`已应用预置：${SCENARIO_PRESETS.find((item) => item.id === id)?.name ?? id}`);
    run.startScan(scenario.snapshot);
  } else {
    ui.toast(scenario.lastError ?? "预置场景校验失败");
  }
}

async function importScene(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const raw = JSON.parse(await file.text()) as Record<string, unknown>;
    const scene = (raw.scene ?? raw) as Scene;
    if (scenario.apply(scene)) {
      ui.toast("场景已导入并重算");
      run.startScan(scenario.snapshot);
    } else {
      ui.toast(scenario.lastError ?? "场景导入失败");
    }
  } catch (error) {
    ui.toast(error instanceof Error ? error.message : String(error));
  }
}

async function importEfficiency(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  efficiencyError.value = "";
  efficiencyPreview.value = null;
  try {
    const raw = JSON.parse(await file.text()) as Record<string, unknown>;
    if (typeof raw.id !== "string" || typeof raw.label !== "string") {
      throw new Error("效率档缺少 id 或 label");
    }
    if (raw.id === "theory-v1" || raw.id === "assumed-v1") {
      throw new Error("不能覆盖内置效率档 ID");
    }
    const numeric = ["compute", "hbm", "l2", "network"] as const;
    for (const key of numeric) {
      if (typeof raw[key] !== "number" || !(raw[key] as number > 0) || (raw[key] as number > 1)) {
        throw new Error(`${key} 必须在 (0,1]`);
      }
    }
    efficiencyPreview.value = {
      id: raw.id,
      label: raw.label,
      compute: raw.compute as number,
      vector: typeof raw.vector === "number" ? raw.vector : (raw.compute as number),
      hbm: raw.hbm as number,
      l2: raw.l2 as number,
      network: raw.network as number,
      host: typeof raw.host === "number" ? raw.host : 1,
      assumed: Boolean(raw.assumed),
      source: typeof raw.source === "string" ? raw.source : "用户导入效率档",
    };
    efficiencyFile.value = file.name;
  } catch (error) {
    efficiencyError.value = error instanceof Error ? error.message : String(error);
  }
}

function useEfficiency(): void {
  if (!efficiencyPreview.value) return;
  registerEfficiency(efficiencyPreview.value);
  scenario.refreshCatalog();
  ui.toast(`效率档 ${efficiencyPreview.value.id} 已注册；在场景配置中显式选择后才生效`);
  efficiencyPreview.value = null;
  efficiencyFile.value = "";
}

function useModel(id: string): void {
  const ok = scenario.apply({ ...scenario.draft, modelId: id });
  if (ok) {
    ui.toast(`已切换到 ${id}`);
    run.startScan(scenario.snapshot);
  } else {
    ui.toast(scenario.lastError ?? "场景校验失败");
  }
}

function resetUi(): void {
  scenario.reset();
  run.startScan(scenario.snapshot);
}

function exportAssets(): void {
  downloadJson("catalog-snapshot.json", {
    scene: scenario.snapshot,
    sceneHash: scenario.sceneHash,
    models: models.value,
    devices: scenario.devices,
    topologies: scenario.topologies,
    efficiencies: scenario.efficiencies,
  });
  ui.toast("已导出资产快照");
}
</script>

<template>
  <div>
    <div class="page-head">
      <div>
        <h1>资产管理</h1>
        <div class="sub">
          {{ models.length }} 个模型 · {{ scenario.devices.length }} 个设备 · {{ scenario.topologies.length }} 个拓扑 ·
          只有显式导入才改变预测口径
        </div>
      </div>
      <div class="page-actions">
        <button @click="exportAssets">导出资产快照</button>
        <button @click="resetUi">恢复真实演示场景</button>
      </div>
    </div>

    <div class="card" style="margin-bottom: 16px">
      <div class="card-head">
        <div><h2>预置场景</h2><div class="sub">DeepSeek-V4.1-Flash 的原生 BF16、W8A8 与 FP4 部署口径</div></div>
        <span class="tag warn">V4.1 高级路径代理</span>
      </div>
      <div class="chips">
        <button v-for="preset in SCENARIO_PRESETS" :key="preset.id" class="chip" @click="usePreset(preset.id)">
          {{ preset.name }}
        </button>
      </div>
      <div class="sub" style="margin-top: 8px">
        TP8 / DP4 / EP32，32 卡容量基线（arrival=0）；compress_ratios、DSA indexer、Engram、hc_mult、视觉塔未实现，按 MLA-like 代理。
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-head"><h2>导入模型 config.json</h2><span class="tag warn">不执行 auto_map</span></div>
        <div class="form-grid">
          <label class="field full">
            选择本地 config.json
            <input type="file" accept=".json" data-testid="model-config-input" @change="importConfig" />
          </label>
        </div>
        <div v-if="configError" class="notice warn" style="margin-top: 10px">{{ configError }}</div>
        <div v-if="preview" style="margin-top: 12px">
          <div class="notice">
            <b>{{ preview.model.name }}</b> · {{ preview.model.numLayers }} 层 · H={{ preview.model.hidden }} ·
            Q/KV={{ preview.model.qHeads }}/{{ preview.model.kvHeads }} · {{ preview.model.attention }} ·
            {{ preview.model.ffn === "moe" ? `${preview.model.experts} 专家 top-${preview.model.topK}` : "Dense" }}
            <div v-for="warning in preview.warnings" :key="warning" class="sub">· {{ warning }}</div>
          </div>
          <div class="row" style="margin-top: 10px">
            <button class="primary" @click="usePreview">注册并应用</button>
            <span class="sub">{{ fileName }} · 状态 partial</span>
          </div>
        </div>
        <div v-else class="sub" style="margin-top: 10px">
          仅解析配置字段；未知/缺失字段会保留警告，不能把导入模型当作已验证资产。
        </div>
      </div>

      <div class="card">
        <div class="card-head"><h2>场景与存储</h2><span class="tag" :class="scenario.storageAvailable ? 'ok' : 'warn'">{{ scenario.storageAvailable ? "本地存储可用" : "内存回退" }}</span></div>
        <dl class="kv-list">
          <dt>场景哈希</dt><dd class="mono">{{ scenario.sceneHash.slice(0, 24) }}</dd>
          <dt>修订</dt><dd>{{ scenario.revision }}</dd>
          <dt>模型</dt><dd>{{ scenario.snapshot.modelId }}</dd>
          <dt>设备</dt><dd>{{ scenario.snapshot.devices.join(", ") }}</dd>
          <dt>拓扑</dt><dd>{{ scenario.snapshot.topologyId }}</dd>
          <dt>模式</dt><dd>{{ scenario.snapshot.mode }}</dd>
          <dt>自有模型</dt><dd>{{ customModels.length }}</dd>
        </dl>
        <div class="field" style="margin-top: 12px">
          导入报告或场景 JSON
          <input type="file" accept=".json" data-testid="scene-input" @change="importScene" />
        </div>
        <div class="notice" style="margin-top: 10px">
          存储不可用时回退会话内存；迁移失败保留旧快照；自定义模型保存在本地，换机器需重新导入 config.json。
        </div>
      </div>
    </div>

    <div class="card" style="margin-bottom: 16px">
      <div class="card-head"><h2>导入离线校准效率档</h2><span class="tag warn">人工审核后显式选择</span></div>
      <div class="form-grid">
        <label class="field full">
          选择 efficiency JSON
          <input type="file" accept=".json" data-testid="efficiency-input" @change="importEfficiency" />
        </label>
      </div>
      <div v-if="efficiencyError" class="notice warn" style="margin-top: 10px">{{ efficiencyError }}</div>
      <div v-if="efficiencyPreview" style="margin-top: 10px">
        <div class="notice">
          <b>{{ efficiencyPreview.label }}</b> · {{ efficiencyPreview.id }} · compute {{ efficiencyPreview.compute }} ·
          hbm {{ efficiencyPreview.hbm }} · l2 {{ efficiencyPreview.l2 }} · network {{ efficiencyPreview.network }}
        </div>
        <div class="row" style="margin-top: 10px">
          <button class="primary" @click="useEfficiency">注册效率档</button>
          <span class="sub">{{ efficiencyFile }}</span>
        </div>
      </div>
      <div v-else class="sub" style="margin-top: 10px">
        校准文件只写入候选效率档；不会自动改变当前场景。选择后仍需在场景配置中显式应用并重算。
      </div>
    </div>

    <div class="card" style="margin-bottom: 16px">
      <div class="card-head"><h2>模型</h2><span class="tag">{{ models.length }}</span></div>
      <div class="scroll">
        <table>
          <thead><tr><th>ID</th><th>名称</th><th>来源</th><th>支持</th><th>核验</th><th>说明</th><th></th></tr></thead>
          <tbody>
            <tr v-for="model in models" :key="model.id" :class="{ selected: scenario.snapshot.modelId === model.id }">
              <td class="mono">{{ model.id }}</td>
              <td>{{ model.name }}</td>
              <td>{{ model.source }}</td>
              <td><span class="tag" :class="model.support === 'verified' ? 'ok' : model.support === 'synthetic' ? 'muted' : 'warn'">{{ model.support }}</span></td>
              <td>{{ model.verified ? "是" : "否" }}</td>
              <td class="wrap">{{ model.notes.join("；") }}</td>
              <td><button class="small" @click="useModel(model.id)">使用</button></td>
            </tr>
          </tbody>
        </table>
      </div>
      <div v-if="PENDING_MODELS.length" class="notice warn" style="margin-top: 10px">
        待补配置：{{ PENDING_MODELS.map((item) => `${item.name}（${item.reason}）`).join("；") }}。这些模型不进入可估算目录。
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-head"><h2>设备</h2><span class="tag">{{ scenario.devices.length }}</span><span class="tag ok">规格 {{ calibrationSummary.datasheet }}</span><span class="tag warn">估算 {{ calibrationSummary.estimated }}</span><span class="tag muted">实测 {{ calibrationSummary.measured }}</span></div>
        <div class="sub" style="margin-bottom: 8px">真实设备：compute / HBM 来自厂商公开页；L2 / units / tile / vector / launch 为估算。效率档目前全部为 assumed-v1，尚无 per-op 实测校准。</div>
        <div class="scroll">
          <table>
            <thead><tr><th>ID</th><th>显存</th><th>BF16</th><th>HBM</th><th>L2</th><th>单元</th><th>tile</th><th>启动</th><th>支持</th><th>校准</th><th>来源</th></tr></thead>
            <tbody>
              <tr v-for="device in scenario.devices" :key="device.id" :class="{ selected: scenario.snapshot.devices[0] === device.id }">
                <td class="mono">{{ device.id }}</td>
                <td>{{ deviceMemoryLabel(device) }}</td>
                <td>{{ (device.denseFlops / 1e12).toFixed(0) }} TF</td>
                <td>{{ (device.hbmBw / 1e9).toFixed(0) }} GB/s</td>
                <td>{{ (device.l2Bytes / 2 ** 20).toFixed(0) }} MiB</td>
                <td>{{ device.units }}</td>
                <td>{{ device.tile.m }}×{{ device.tile.n }}×{{ device.tile.k }}</td>
                <td>{{ (device.launchS * 1e6).toFixed(1) }} µs</td>
                <td><span class="tag muted">{{ device.support }}</span></td>
                <td>
                  <span
                    class="tag"
                    :class="device.calibration?.status === 'datasheet' ? 'ok' : device.calibration?.status === 'estimated' ? 'warn' : 'muted'"
                    :title="`verified: ${device.calibration?.verifiedFields.join(', ') ?? '—'}; estimated: ${device.calibration?.estimatedFields.join(', ') ?? '—'}; efficiency: ${device.calibration?.efficiencyStatus ?? 'assumed'}`"
                  >
                    {{ device.calibration?.status === 'datasheet' ? '规格' : device.calibration?.status === 'estimated' ? '估算' : device.calibration?.status === 'measured' ? '实测' : '未登记' }}
                  </span>
                </td>
                <td class="wrap">{{ device.source }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>拓扑与效率档</h2><span class="tag">{{ scenario.topologies.length + scenario.efficiencies.length }}</span></div>
        <div class="scroll">
          <table>
            <thead><tr><th>ID</th><th>类型</th><th>规模</th><th>域内</th><th>跨域</th><th>状态</th></tr></thead>
            <tbody>
              <tr v-for="topology in scenario.topologies" :key="topology.id">
                <td class="mono">{{ topology.id }}</td>
                <td>拓扑</td>
                <td>{{ topology.cards }} 卡 / {{ topology.cardsPerDomain }}/域</td>
                <td>{{ (topology.intraBw / 1e9).toFixed(0) }} GB/s</td>
                <td>{{ topology.interBw === null ? "缺失" : `${(topology.interBw / 1e9).toFixed(0)} GB/s` }}</td>
                <td><span class="tag" :class="topology.support === 'partial' ? 'warn' : 'muted'">{{ topology.support === 'verified' ? '核验' : topology.support === 'partial' ? '部分' : '合成' }}</span></td>
              </tr>
              <tr v-for="efficiency in scenario.efficiencies" :key="efficiency.id">
                <td class="mono">{{ efficiency.id }}</td>
                <td>效率档</td>
                <td>c {{ efficiency.compute }} / h {{ efficiency.hbm }} / l {{ efficiency.l2 }}</td>
                <td>n {{ efficiency.network }}</td>
                <td>{{ efficiency.assumed ? "假设" : "物理" }}</td>
                <td><span class="tag" :class="efficiency.assumed ? 'warn' : 'ok'">{{ efficiency.source }}</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>
