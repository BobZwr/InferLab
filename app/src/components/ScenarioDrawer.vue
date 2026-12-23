<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useUiStore } from "../stores/ui";
import type { ModelPrecisionOption, Scene } from "../schema/types";
import {
  PENDING_MODELS,
  SCENARIO_PRESETS,
  buildPreset,
  createRealScene,
  getDevice,
  precisionOptionsFor,
} from "../catalog";
import { resolvePrecision } from "../core/ir/shapes";

const scenario = useScenarioStore();
const ui = useUiStore();
const emit = defineEmits<{ (event: "close"): void; (event: "applied"): void }>();

const local = ref<Scene>(clone(scenario.draft));
const error = ref("");
const tab = ref<"model" | "parallel" | "runtime" | "pd">("model");
const precisionNotes = ref<string[]>([]);
const precisionId = ref("");

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function samePrecision(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

watch(
  () => ui.configOpen,
  (open) => {
    if (open) {
      local.value = clone(scenario.draft);
      error.value = "";
      syncPrecisionId();
      refreshPrecision();
    }
  },
);

watch(
  () => [local.value.precision, local.value.devices],
  () => refreshPrecision(),
  { deep: true },
);

const model = computed(() => scenario.models.find((item) => item.id === local.value.modelId));
const precisionOptions = computed(() => precisionOptionsFor(model.value));
const selectedPrecision = computed(() =>
  precisionOptions.value.find((option) => option.id === precisionId.value),
);

function syncPrecisionId(): void {
  const options = precisionOptions.value;
  const match = options.find((option) => samePrecision(option.precision, local.value.precision));
  if (match) {
    precisionId.value = match.id;
    return;
  }
  const first = options[0];
  if (first) {
    precisionId.value = first.id;
    local.value.precision = clone(first.precision);
  }
}

function applyPrecision(): void {
  const option: ModelPrecisionOption | undefined = precisionOptions.value.find(
    (item) => item.id === precisionId.value,
  );
  if (option) local.value.precision = clone(option.precision);
}

watch(
  () => local.value.precision,
  () => {
    const match = precisionOptions.value.find((option) =>
      samePrecision(option.precision, local.value.precision),
    );
    if (match) precisionId.value = match.id;
  },
  { deep: true },
);

watch(
  () => local.value.modelId,
  (id) => {
    const spec = scenario.models.find((item) => item.id === id);
    if (spec?.ffn === "dense" && local.value.parallel.ep > 1) local.value.parallel.ep = 1;
    syncPrecisionId();
  },
);
const realModels = computed(() => scenario.models.filter((item) => item.support !== "synthetic"));
const syntheticModels = computed(() => scenario.models.filter((item) => item.support === "synthetic"));
const realDevices = computed(() => scenario.devices.filter((item) => item.support !== "synthetic"));
const syntheticDevices = computed(() => scenario.devices.filter((item) => item.support === "synthetic"));

const changedKeys = computed(() => {
  const keys = [
    "modelId",
    "devices",
    "topologyId",
    "mode",
    "efficiencyId",
    "precision",
    "parallel",
    "workload",
    "runtime",
    "slo",
    "pd",
  ] as const;
  return keys.filter(
    (key) => JSON.stringify(scenario.snapshot[key]) !== JSON.stringify(local.value[key]),
  );
});

function refreshPrecision(): void {
  const device = getDevice(local.value.devices[0]);
  if (!device) {
    precisionNotes.value = ["未选择设备"];
    return;
  }
  try {
    const resolved = resolvePrecision(local.value.precision, device);
    precisionNotes.value = resolved.notes.length ? resolved.notes : [`${device.id}：精度路径可用`];
  } catch (err) {
    precisionNotes.value = [err instanceof Error ? err.message : String(err)];
  }
}

function usePreset(id: (typeof SCENARIO_PRESETS)[number]["id"]): void {
  local.value = buildPreset(id, createRealScene());
  tab.value = "model";
  syncPrecisionId();
  refreshPrecision();
}

function toggleDevice(id: string): void {
  const current = local.value.devices;
  if (current.includes(id)) {
    if (current.length === 1) {
      ui.toast("至少保留一款设备");
      return;
    }
    local.value.devices = current.filter((item) => item !== id);
  } else {
    local.value.devices = [...current, id];
  }
}

function sloInput(key: "ttftP99Ms" | "itlP99Ms" | "e2eP99Ms", event: Event): void {
  const raw = (event.target as HTMLInputElement).value;
  local.value.slo[key] = raw === "" ? null : Number(raw);
}

function apply(): void {
  error.value = "";
  const ok = scenario.apply(local.value);
  if (!ok) {
    error.value = scenario.lastError ?? "场景校验失败";
    return;
  }
  emit("applied");
  ui.toast("场景已应用，旧结果已标为待重算");
  emit("close");
}

function resetUi(): void {
  scenario.reset();
  local.value = clone(scenario.draft);
  refreshPrecision();
}
</script>

<template>
  <template v-if="ui.configOpen">
    <div class="drawer-backdrop" @click="emit('close')"></div>
    <aside class="drawer" role="dialog" aria-label="场景配置">
      <div class="drawer-head">
        <div>
          <h2>场景配置</h2>
          <div class="sub">提交后生成新的冻结快照；旧结果标记为过期，不会自动回到内置默认假设。</div>
        </div>
        <button class="ghost" @click="emit('close')">关闭</button>
      </div>
      <div class="drawer-body">
        <div v-if="error" class="notice warn" style="margin-bottom: 14px">{{ error }}</div>
        <div v-if="changedKeys.length" class="notice" style="margin-bottom: 14px">
          将修改：{{ changedKeys.join("、") }}。提交后生成新快照，旧结果标记为待重算。
        </div>
        <div v-else class="notice" style="margin-bottom: 14px">当前草稿与冻结快照一致。</div>
        <div class="tabs" style="margin-bottom: 16px">
          <button :class="{ on: tab === 'model' }" @click="tab = 'model'">模型与精度</button>
          <button :class="{ on: tab === 'parallel' }" @click="tab = 'parallel'">并行与负载</button>
          <button :class="{ on: tab === 'runtime' }" @click="tab = 'runtime'">运行时与 SLO</button>
          <button :class="{ on: tab === 'pd' }" @click="tab = 'pd'">PD</button>
        </div>
        <div v-show="tab === 'model'">
        <div class="section-title">预置场景</div>
        <div class="chips">
          <button v-for="preset in SCENARIO_PRESETS" :key="preset.id" class="chip" @click="usePreset(preset.id)">
            {{ preset.name }}
          </button>
        </div>
        <div class="sub" style="margin: 6px 0 14px">
          V4.1 的 DSA/CSA indexer、hc_mult 与视觉塔未进入主账；Engram 按 Host DDR proxy 计，预置仍为 MLA-like 代理，状态 partial。
        </div>
        <div class="section-title">模型与设备</div>
        <div class="form-grid">
          <label class="field full">
            模型
            <select v-model="local.modelId">
              <optgroup label="真实配置（config 已核对，未上机验证）">
                <option v-for="item in realModels" :key="item.id" :value="item.id">
                  {{ item.name }} · {{ item.id }}
                </option>
              </optgroup>
              <optgroup v-if="syntheticModels.length" label="合成夹具">
                <option v-for="item in syntheticModels" :key="item.id" :value="item.id">
                  {{ item.name }} · {{ item.id }}
                </option>
              </optgroup>
            </select>
          </label>
          <div class="field full">
            设备（多选）
            <div class="sub" style="margin-top: 4px">真实硬件（规格部分估算）</div>
            <div class="chips">
              <button
                v-for="device in realDevices"
                :key="device.id"
                class="chip"
                :class="{ on: local.devices.includes(device.id) }"
                :title="device.source"
                @click="toggleDevice(device.id)"
              >
                {{ device.name }}
              </button>
            </div>
            <template v-if="syntheticDevices.length">
              <div class="sub" style="margin-top: 8px">合成设备</div>
              <div class="chips">
                <button
                  v-for="device in syntheticDevices"
                  :key="device.id"
                  class="chip"
                  :class="{ on: local.devices.includes(device.id) }"
                  @click="toggleDevice(device.id)"
                >
                  {{ device.name }}
                </button>
              </div>
            </template>
          </div>
          <label class="field">
            拓扑
            <select v-model="local.topologyId">
              <option v-for="topology in scenario.topologies" :key="topology.id" :value="topology.id">
                {{ topology.name }} · {{ topology.cards }} 卡
              </option>
            </select>
          </label>
          <label class="field">
            模式
            <select v-model="local.mode">
              <option value="theory">理论（经验倍率=1）</option>
              <option value="expected">预期（读取效率档）</option>
            </select>
          </label>
          <label class="field">
            效率档
            <select v-model="local.efficiencyId">
              <option :value="null">自动 / 假设预期</option>
              <option v-for="efficiency in scenario.efficiencies" :key="efficiency.id" :value="efficiency.id">
                {{ efficiency.label }} · {{ efficiency.id }}
              </option>
            </select>
          </label>
          <div class="field">
            待补配置
            <small>{{ PENDING_MODELS.map((item) => item.name).join(" / ") }}：公开 config 未取得</small>
          </div>
          <div class="field">
            模型摘要
            <small v-if="model">
              {{ model.numLayers }} 层 · H={{ model.hidden }} · Q/KV={{ model.qHeads }}/{{ model.kvHeads }} ·
              {{ model.ffn === "moe" ? `${model.experts} 专家 top-${model.topK}` : "Dense" }}
            </small>
          </div>
        </div>

        <div class="section-title">精度（模型 config）</div>
        <div class="sub" style="margin: -4px 0 10px">
          只列出 config 声明的精度方案，不再允许自由组合；expert 只作用于 routed experts。
        </div>
        <label class="field">
          精度方案
          <select v-model="precisionId" @change="applyPrecision">
            <option v-for="option in precisionOptions" :key="option.id" :value="option.id">
              {{ option.label }}
            </option>
          </select>
        </label>
        <div v-if="selectedPrecision" class="notice" style="margin-top: 10px">
          {{ selectedPrecision.description }}
        </div>
        <div class="notice" style="margin-top: 10px">
          {{ precisionNotes.join("；") }}
        </div>

        </div>
        <div v-show="tab === 'parallel'">
        <div class="section-title">并行与负载</div>
        <div class="form-grid">
          <label class="field" v-for="key in (['tp', 'pp', 'dp', 'pcp', 'dcp', 'ep'] as const)" :key="key">
            {{ key.toUpperCase() }}
            <input v-model.number="local.parallel[key]" type="number" min="1" step="1" />
          </label>
          <label class="field">
            prompt tokens
            <input v-model.number="local.workload.prompt" type="number" min="1" step="1" />
          </label>
          <label class="field">
            output tokens
            <input v-model.number="local.workload.output" type="number" min="1" step="1" />
          </label>
          <label class="field">
            batch / 副本
            <input v-model.number="local.workload.batchPerReplica" type="number" min="1" step="1" />
          </label>
          <label class="field">
            arrival req/s
            <input v-model.number="local.workload.arrivalRps" type="number" min="0" step="0.1" />
          </label>
        </div>

        </div>
        <div v-show="tab === 'runtime'">
        <div class="section-title">运行时</div>
        <div class="sub" style="margin: -4px 0 10px">
          block/chunk tokens 只进入真实数据集回放；解析估算仍按整段 prefill 计，不会改变扫描结果。
        </div>
        <div class="form-grid">
          <label class="field">
            block tokens（回放前缀对齐）
            <input v-model.number="local.runtime.blockTokens" type="number" min="1" step="1" />
          </label>
          <label class="field">
            prefix tokens
            <input v-model.number="local.runtime.prefixTokens" type="number" min="0" step="1" />
          </label>
          <label class="field">
            chunk tokens（仅回放）
            <input v-model.number="local.runtime.chunkTokens" type="number" min="1" step="1" />
          </label>
          <label class="field">
            首 token
            <select v-model="local.runtime.firstToken">
              <option value="P">P（D 只服务 O−1）</option>
              <option value="D">D（交接+首步进 TTFT）</option>
            </select>
          </label>
          <label class="field">
            KV 卸载 tokens
            <input v-model.number="local.runtime.offloadTokens" type="number" min="0" step="1" />
          </label>
          <label class="field">
            投机草稿步数
            <input v-model.number="local.runtime.draftSteps" type="number" min="0" step="1" />
          </label>
          <label class="field">
            草稿接受率（0–1）
            <input
              v-model.number="local.runtime.draftAcceptance"
              type="number"
              min="0"
              max="1"
              step="0.05"
            />
          </label>
          <label class="field full">
            <span><input v-model="local.runtime.includeMtp" type="checkbox" /> 计入 MTP / DSpark（decode 算子与 MTP KV）</span>
          </label>
          <label class="field full">
            <span><input v-model="local.runtime.sparseKvInt8" type="checkbox" /> W8A8 稀疏 KV INT8（仅 DeepSeek V4.1，1765 B/token）</span>
          </label>
          <label class="field full">
            <span><input v-model="local.runtime.continuous" type="checkbox" /> 连续批处理</span>
          </label>
        </div>

        <div class="section-title">SLO（留空=未知）</div>
        <div class="form-grid">
          <label class="field">
            TTFT p99 ms
            <input type="number" min="0" step="1" :value="local.slo.ttftP99Ms ?? ''" @input="sloInput('ttftP99Ms', $event)" />
          </label>
          <label class="field">
            ITL p99 ms
            <input type="number" min="0" step="1" :value="local.slo.itlP99Ms ?? ''" @input="sloInput('itlP99Ms', $event)" />
          </label>
          <label class="field">
            E2E p99 ms
            <input type="number" min="0" step="1" :value="local.slo.e2eP99Ms ?? ''" @input="sloInput('e2eP99Ms', $event)" />
          </label>
        </div>

        </div>
        <div v-show="tab === 'pd'">
        <div class="section-title">PD 分离</div>
        <div class="form-grid">
          <label class="field">
            模式
            <select v-model="local.pd.mode">
              <option value="mixed">混部</option>
              <option value="split">分离</option>
            </select>
          </label>
          <label class="field">
            总预算卡
            <input v-model.number="local.pd.budget" type="number" min="2" step="8" />
          </label>
          <label class="field">
            P 初始卡
            <input v-model.number="local.pd.initialP" type="number" min="1" step="8" />
          </label>
          <label class="field">
            P 设备
            <select v-model="local.pd.pDeviceId">
              <option v-for="device in scenario.devices" :key="device.id" :value="device.id">{{ device.name }}</option>
            </select>
          </label>
          <label class="field">
            D 设备
            <select v-model="local.pd.dDeviceId">
              <option v-for="device in scenario.devices" :key="device.id" :value="device.id">{{ device.name }}</option>
            </select>
          </label>
          <label class="field">
            KV 链路 GB/s
            <input v-model.number="local.pd.linkGBs" type="number" min="0.1" step="1" />
          </label>
          <label class="field">
            连接启动 µs
            <input v-model.number="local.pd.setupUs" type="number" min="0" step="1" />
          </label>
        </div>
        </div>
      </div>
      <div class="drawer-foot">
        <button class="ghost" @click="resetUi">恢复真实演示场景</button>
        <span class="spacer"></span>
        <button @click="emit('close')">取消</button>
        <button class="primary" @click="apply">应用并重算</button>
      </div>
    </aside>
  </template>
</template>
