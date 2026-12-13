<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { shortDeviceName } from "../ui/deviceNames";
import { buildPlacement, worldSize } from "../core/placement/ranks";
import { getDevice, getModel, getTopology, precisionOptionsFor } from "../catalog";
import { resolvePrecision } from "../core/ir/shapes";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const modelId = ref(scenario.snapshot.modelId);
const devices = ref<string[]>([...scenario.snapshot.devices]);
const topologyId = ref(scenario.snapshot.topologyId);
const precisionId = ref("");
const hardwareOpen = ref(false);

const precisionOptions = computed(() => precisionOptionsFor(getModel(modelId.value)));

function samePrecision(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

function sync(): void {
  modelId.value = scenario.snapshot.modelId;
  devices.value = [...scenario.snapshot.devices];
  topologyId.value = scenario.snapshot.topologyId;
  const options = precisionOptionsFor(getModel(modelId.value));
  precisionId.value =
    options.find((option) => samePrecision(option.precision, scenario.snapshot.precision))?.id ??
    "";
}

watch(
  () => modelId.value,
  () => {
    const options = precisionOptions.value;
    if (precisionId.value && !options.some((option) => option.id === precisionId.value)) {
      precisionId.value = "";
    }
  },
);

watch(() => scenario.revision, sync, { immediate: true });

function toggleDevice(id: string): void {
  if (devices.value.includes(id)) {
    if (devices.value.length === 1) {
      ui.toast("至少保留一台硬件");
      return;
    }
    devices.value = devices.value.filter((item) => item !== id);
  } else {
    if (devices.value.length >= 12) {
      ui.toast("最多同时选择 12 台硬件");
      return;
    }
    devices.value = [...devices.value, id];
  }
}

function selectAllDevices(): void {
  devices.value = scenario.devices.slice(0, 12).map((device) => device.id);
}

function apply(): void {
  const selected =
    precisionOptions.value.find((option) => option.id === precisionId.value) ??
    precisionOptions.value[0];
  const selectedPrecision = selected ? { ...selected.precision } : scenario.snapshot.precision;
  const safeParallel = { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 };
  const modelSpec = getModel(modelId.value);
  const deviceSpec = getDevice(devices.value[0]);
  const topologySpec = getTopology(topologyId.value);
  let parallel = { ...scenario.snapshot.parallel };
  if (modelSpec?.ffn === "dense" && parallel.ep > 1) parallel.ep = 1;
  if (topologySpec && worldSize(parallel) > topologySpec.cards) parallel = safeParallel;
  if (modelSpec && deviceSpec && topologySpec) {
    try {
      const precision = resolvePrecision(selectedPrecision, deviceSpec);
      buildPlacement(
        {
          ...scenario.snapshot,
          modelId: modelId.value,
          devices: [...devices.value],
          topologyId: topologyId.value,
          parallel,
        },
        modelSpec,
        deviceSpec,
        topologySpec,
        precision,
      );
    } catch {
      parallel = safeParallel;
    }
  }
  const pDeviceId = devices.value.includes(scenario.snapshot.pd.pDeviceId)
    ? scenario.snapshot.pd.pDeviceId
    : devices.value[0];
  const dDeviceId = devices.value.includes(scenario.snapshot.pd.dDeviceId)
    ? scenario.snapshot.pd.dDeviceId
    : devices.value[1] ?? devices.value[0];
  const next = {
    ...scenario.snapshot,
    modelId: modelId.value,
    devices: [...devices.value],
    topologyId: topologyId.value,
    parallel,
    precision: selectedPrecision,
    pd: {
      ...scenario.snapshot.pd,
      pDeviceId,
      dDeviceId,
    },
  };
  if (!scenario.apply(next)) {
    ui.toast(scenario.lastError ?? "数据源校验失败");
    return;
  }
  ui.initDevices(scenario.snapshot.devices);
  run.startScan(scenario.snapshot);
  hardwareOpen.value = false;
  ui.toast("已切换图表数据源并重算");
}

const deviceSummary = computed(() => {
  const labels = devices.value.map(shortDeviceName);
  return labels.length <= 2 ? labels.join(" · ") : `${labels.slice(0, 2).join(" · ")} +${labels.length - 2}`;
});
</script>

<template>
  <div class="workspace-bar">
    <span class="source-label">图表数据源</span>
    <label class="source-field">
      模型
      <select v-model="modelId" aria-label="图表模型">
        <option v-for="model in scenario.models" :key="model.id" :value="model.id">
          {{ model.name }}
        </option>
      </select>
    </label>
    <details
      class="source-menu"
      :open="hardwareOpen"
      @toggle="(event) => (hardwareOpen = (event.target as HTMLDetailsElement).open)"
    >
      <summary>硬件 {{ devices.length }}/{{ scenario.devices.length }} · {{ deviceSummary }}</summary>
      <div class="source-pop">
        <div class="chips">
          <button
            v-for="device in scenario.devices"
            :key="device.id"
            class="chip"
            :class="{ on: devices.includes(device.id) }"
            :title="device.source"
            @click="toggleDevice(device.id)"
          >
            {{ shortDeviceName(device.id) }}
          </button>
        </div>
        <div class="row end" style="margin-top: 10px">
          <button class="small" @click="selectAllDevices">全选</button>
        </div>
      </div>
    </details>
    <label class="source-field">
      拓扑
      <select v-model="topologyId" aria-label="图表拓扑">
        <option v-for="topology in scenario.topologies" :key="topology.id" :value="topology.id">
          {{ topology.name }}
        </option>
      </select>
    </label>
    <label class="source-field">
      精度
      <select v-model="precisionId" aria-label="图表精度">
        <option v-if="precisionId === ''" value="" disabled>当前精度不在模型声明中</option>
        <option v-for="option in precisionOptions" :key="option.id" :value="option.id">
          {{ option.label }}
        </option>
      </select>
    </label>
    <button class="primary small" :disabled="run.status === 'running' || run.status === 'partial'" @click="apply">
      应用并重算
    </button>
    <span class="sub source-hint">图表/前沿/回放共用；精度只列模型 config 声明的方案</span>
  </div>
</template>
