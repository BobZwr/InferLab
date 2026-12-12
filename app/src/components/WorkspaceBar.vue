<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useScenarioStore } from "../stores/scenario";
import { useRunStore } from "../stores/run";
import { useUiStore } from "../stores/ui";
import { shortDeviceName } from "../ui/deviceNames";
import { buildPlacement, worldSize } from "../core/placement/ranks";
import { getDevice, getModel, getTopology } from "../catalog";
import { resolvePrecision } from "../core/ir/shapes";

const scenario = useScenarioStore();
const run = useRunStore();
const ui = useUiStore();

const modelId = ref(scenario.snapshot.modelId);
const devices = ref<string[]>([...scenario.snapshot.devices]);
const topologyId = ref(scenario.snapshot.topologyId);
const precisionKey = ref("");
const hardwareOpen = ref(false);

const precisionPresets = [
  { id: "native-bf16", label: "原生 BF16", w: "BF16", a: "BF16" },
  { id: "native-fp16", label: "原生 FP16", w: "FP16", a: "FP16" },
  { id: "fp8", label: "FP8", w: "FP8", a: "FP8" },
  { id: "w8a8", label: "W8A8 / INT8", w: "INT8", a: "INT8" },
  { id: "w4a8", label: "W4A8", w: "W4A8", a: "FP8" },
  { id: "mxfp4", label: "MXFP4", w: "MXFP4", a: "MXFP4" },
  { id: "w4a4", label: "W4A4", w: "W4A4", a: "FP4" },
] as const;

function precisionFrom(key: string): { w: string; a: string } {
  const preset = precisionPresets.find((item) => item.id === key);
  return preset ? { w: preset.w, a: preset.a } : { w: "BF16", a: "BF16" };
}

function precisionKeyOf(w: string, a: string): string {
  const preset = precisionPresets.find((item) => item.w === w && item.a === a);
  return preset?.id ?? "native-bf16";
}

function sync(): void {
  modelId.value = scenario.snapshot.modelId;
  devices.value = [...scenario.snapshot.devices];
  topologyId.value = scenario.snapshot.topologyId;
  precisionKey.value = precisionKeyOf(
    scenario.snapshot.precision.w,
    scenario.snapshot.precision.a,
  );
}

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
  const nextPrecision = precisionFrom(precisionKey.value);
  const safeParallel = { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 };
  const modelSpec = getModel(modelId.value);
  const deviceSpec = getDevice(devices.value[0]);
  const topologySpec = getTopology(topologyId.value);
  let parallel = { ...scenario.snapshot.parallel };
  if (modelSpec?.ffn === "dense" && parallel.ep > 1) parallel.ep = 1;
  if (topologySpec && worldSize(parallel) > topologySpec.cards) parallel = safeParallel;
  if (modelSpec && deviceSpec && topologySpec) {
    try {
      const precision = resolvePrecision(scenario.snapshot.precision, deviceSpec);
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
    precision: {
      ...scenario.snapshot.precision,
      w: nextPrecision.w as typeof scenario.snapshot.precision.w,
      a: nextPrecision.a as typeof scenario.snapshot.precision.a,
    },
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
      <select v-model="precisionKey" aria-label="图表精度">
        <option v-for="preset in precisionPresets" :key="preset.id" :value="preset.id">
          {{ preset.label }}
        </option>
      </select>
    </label>
    <button class="primary small" :disabled="run.status === 'running' || run.status === 'partial'" @click="apply">
      应用并重算
    </button>
    <span class="sub source-hint">图表/前沿/回放共用；切换模型/拓扑会自动校验并行</span>
  </div>
</template>
