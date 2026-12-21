import { describe, expect, it } from "vitest";
import { createRealScene, getDevice, getModel, getTopology, listDevices, listModels, listTopologies, buildPreset, PENDING_MODELS, validateSceneCatalog } from "../../src/catalog";
import {
  customHardwareBundle,
  importDevice,
  importHardware,
  importTopology,
  removeCustomDevice,
  removeCustomTopology,
} from "../../src/catalog/customHardware";
import { exportAssetBundle, importAssetBundle } from "../../src/catalog/bundle";
import { estimateCandidate, scanScene } from "../../src/core/engine";
import { buildPlacement } from "../../src/core/placement/ranks";
import { resolvePrecision } from "../../src/core/ir/shapes";
import { estimateMemory } from "../../src/core/schedule/memory";

describe("real assets", () => {
  it("exposes only real assets in the selectable catalog", () => {
    expect(listModels().every((model) => model.support !== "synthetic")).toBe(true);
    expect(listDevices().every((device) => device.support !== "synthetic")).toBe(true);
    expect(listTopologies().every((topology) => topology.support !== "synthetic")).toBe(true);
    expect(listModels().length).toBeGreaterThanOrEqual(5);
    expect(listModels().some((model) => model.id === "deepseek-v4.1-flash")).toBe(true);
    expect(listModels().some((model) => model.id === "qwen3.5-27b")).toBe(true);
    expect(listModels().some((model) => model.id === "qwen3.5-35b-a3b")).toBe(true);
    expect(listModels().some((model) => model.id === "qwen3.5-397b-a17b")).toBe(true);
    expect(listModels().some((model) => model.id === "qwen4-35b-a3b")).toBe(true);
    expect(listModels().some((model) => model.id === "llama-3.1-8b-instruct")).toBe(false);
    expect(listDevices().length).toBeGreaterThanOrEqual(10);
    const ascendB = listDevices().find((device) => device.id === "huawei-ascend-910b-64gb");
    const ascendC = listDevices().find((device) => device.id === "huawei-ascend-910c-128gb");
    const ascendDt = listDevices().find((device) => device.id === "huawei-ascend-950dt-96gb");
    expect(ascendB?.memoryLabel).toBe("64 GB");
    expect(ascendC?.memoryBytes).toBe(128e9);
    expect(ascendDt?.dtypePeak.FP4).toBe(1561e12);
    expect(listTopologies().length).toBeGreaterThanOrEqual(6);
    const calibrated = listDevices().filter((device) => device.calibration);
    expect(calibrated).toHaveLength(11);
    expect(calibrated.filter((device) => device.calibration?.status === "datasheet")).toHaveLength(8);
    expect(calibrated.filter((device) => device.calibration?.status === "estimated")).toHaveLength(3);
    expect(calibrated.every((device) => device.calibration?.efficiencyStatus === "assumed")).toBe(true);
    expect(listTopologies().every((topology) => topology.support === "partial")).toBe(true);
  });

  it("builds the DeepSeek-V4.1 official precision preset", () => {
    const model = getModel("deepseek-v4.1-flash");
    expect(model?.precisionOptions?.map((option) => option.id)).toEqual([
      "official-fp8-fp4",
      "w8a8-int8",
    ]);
    const official = buildPreset("deepseek-v4.1-flash-official", createRealScene());
    expect(official.modelId).toBe("deepseek-v4.1-flash");
    expect(official.precision.w).toBe("FP8");
    expect(official.precision.a).toBe("FP8");
    expect(official.precision.expert).toBe("FP4");
    expect(official.precision.kv).toBe("FP4");
    expect(official.parallel.ep).toBe(32);
    expect(official.parallel.tp * official.parallel.dp).toBe(32);
    expect(official.topologyId).toBe("nvidia-cluster-1024");
    const candidate = estimateCandidate({ scene: official, deviceId: official.devices[0] });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.peakBytes).not.toBeNull();

    const b200 = estimateCandidate({ scene: official, deviceId: "nvidia-b200-sxm-192gb" });
    const grouped = b200.opCosts.find((op) => op.kind === "grouped_gate_up");
    expect(grouped?.dtype).toContain("FP4");
  }, 30000);
  it("validates catalog references and model context", () => {
    const scene = createRealScene();
    expect(validateSceneCatalog(scene)).toEqual([]);

    const missing = { ...scene, devices: ["huawei-ascend-910c-128gb", "missing-device"] };
    expect(
      validateSceneCatalog(missing).some((item) => item.code === "E_DEVICE_NOT_FOUND"),
    ).toBe(true);

    const overContext = {
      ...scene,
      workload: { ...scene.workload, prompt: 1_048_576, output: 2 },
    };
    expect(
      validateSceneCatalog(overContext).some((item) => item.code === "E_CONTEXT_EXCEEDS_MODEL"),
    ).toBe(true);
  });

  it("loads the default DeepSeek-V4.1 W8A8 + Atlas A3 16-die scene", () => {
    const scene = createRealScene();
    const model = getModel(scene.modelId);
    expect(model?.numLayers).toBe(40);
    expect(model?.hidden).toBe(5120);
    expect(scene.precision).toEqual(
      model?.precisionOptions?.find((option) => option.id === "w8a8-int8")?.precision,
    );
    expect(scene.precision.w).toBe("INT8");
    expect(scene.precision.expert).toBe("INT8");
    expect(scene.precision.kv).toBe("BF16");
    expect(scene.devices).toEqual(["huawei-ascend-910c-die-64gb"]);
    expect(scene.topologyId).toBe("huawei-atlas-900-a3");
    expect(scene.parallel).toMatchObject({ tp: 4, pp: 1, dp: 4, ep: 16 });
    expect(scene.workload.batchPerReplica).toBe(64);
    expect(getTopology(scene.topologyId)?.cards).toBe(16);
    expect(getDevice(scene.devices[0])?.memoryLabel).toBe("64 GB / die");
    const candidate = estimateCandidate({ scene, deviceId: scene.devices[0] });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.status).not.toBe("UNKNOWN");
    expect(candidate.status).not.toBe("OOM");
    expect(candidate.opCosts.length).toBeGreaterThan(100);
    expect(candidate.peakBytes).not.toBeNull();
    expect(candidate.peakBreakdown?.residentBytes).toBeLessThan(64e9);
    expect(candidate.peakBreakdown?.residentBytes).toBeGreaterThan(50e9);
    expect(candidate.peakBytes!).toBeGreaterThan(candidate.peakBreakdown!.residentBytes);
    expect(candidate.peakBreakdown?.weightsBytes).toBeGreaterThan(55e9);
    expect(candidate.peakBreakdown?.kvBytes).toBeLessThan(1e9);
  }, 30000);

  it("matches official checkpoint weight ledgers and generic weight formulas for every Qwen model", () => {
    const cases = [
      { id: "qwen3.5-27b", gpuBytes: 55_562_872_800, hostBytes: 0 },
      { id: "qwen3.5-35b-a3b", gpuBytes: 71_903_655_008, hostBytes: 0 },
      { id: "qwen3.5-397b-a17b", gpuBytes: 806_795_875_168, hostBytes: 0 },
      { id: "qwen4-35b-a3b", gpuBytes: 72_685_606_392, hostBytes: 40_960_917_504 },
    ];
    const topo = getTopology("huawei-atlas-900-a3")!;
    const device = getDevice("nvidia-b200-sxm-192gb")!;
    const base = createRealScene();
    for (const item of cases) {
      const model = getModel(item.id)!;
      const precision = model.precisionOptions!.find((option) => option.id === "official-bf16")!.precision;
      const ledger = model.weightLedgers!["official-bf16"];
      expect(
        ledger.replicatedBytes +
          ledger.tpShardedBytes +
          (ledger.kvShardedBytes ?? 0) +
          ledger.distributedBytes +
          (ledger.hostBytes ?? 0),
      ).toBe(ledger.totalBytes);
      expect(ledger.totalBytes - (ledger.hostBytes ?? 0)).toBe(item.gpuBytes);
      expect(ledger.hostBytes ?? 0).toBe(item.hostBytes);

      // Generic fallback (PP>1 / imported configs) must reconstruct the checkpoint without the ledger.
      const genericModel = { ...model, weightLedgers: undefined };
      const scene = {
        ...base,
        modelId: model.id,
        precision,
        parallel: { tp: 1, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
        workload: { prompt: 16, output: 4, batchPerReplica: 1, arrivalRps: 0 },
      };
      const placement = buildPlacement(
        scene,
        genericModel,
        device,
        topo,
        resolvePrecision(precision, device),
      );
      const memory = estimateMemory({
        placement,
        phase: "D",
        batch: 1,
        residentTokens: 16,
        tokensForOps: 1,
        commBytes: 0,
        expected: false,
        stageLayers: placement.layersPerStage[0],
        stageIndex: 0,
        stageCount: 1,
      });
      expect(Math.abs(memory.weightsBytes - item.gpuBytes) / item.gpuBytes).toBeLessThan(1e-6);
      expect(memory.hostWeightBytes).toBe(item.hostBytes);
    }

    const cardCases = [
      {
        id: "qwen3.5-27b",
        parallel: { tp: 4, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
        expected: 14_582_858_592,
        hostBytes: 0,
      },
      {
        id: "qwen3.5-35b-a3b",
        parallel: { tp: 4, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 16 },
        expected: 6_308_367_232,
        hostBytes: 0,
      },
      {
        id: "qwen4-35b-a3b",
        parallel: { tp: 4, pp: 1, dp: 4, pcp: 1, dcp: 1, ep: 16 },
        expected: 6_504_664_760,
        hostBytes: 40_960_917_504,
      },
    ];
    for (const item of cardCases) {
      const model = getModel(item.id)!;
      const precision = model.precisionOptions!.find((option) => option.id === "official-bf16")!.precision;
      const scene = {
        ...base,
        modelId: model.id,
        precision,
        parallel: item.parallel,
        workload: { prompt: 16, output: 4, batchPerReplica: 1, arrivalRps: 0 },
      };
      const placement = buildPlacement(scene, model, device, topo, resolvePrecision(precision, device));
      const memory = estimateMemory({
        placement,
        phase: "D",
        batch: 1,
        residentTokens: 16,
        tokensForOps: 1,
        commBytes: 0,
        expected: false,
        stageLayers: placement.layersPerStage[0],
        stageIndex: 0,
        stageCount: 1,
      });
      expect(memory.weightsBytes).toBe(item.expected);
      expect(memory.hostWeightBytes).toBe(item.hostBytes);
    }
  }, 30000);

  it("models Qwen4 hybrid attention with linear and full layers", () => {
    const qwen = getModel("qwen4-35b-a3b")!;
    expect(qwen.attentionLayerTypes?.filter((kind) => kind === "linear")).toHaveLength(30);
    expect(qwen.attentionLayerTypes?.filter((kind) => kind === "full")).toHaveLength(10);
    expect(PENDING_MODELS.map((item) => item.id)).toContain("qwen3.8-flash");
    const scene = {
      ...createRealScene(),
      modelId: "qwen4-35b-a3b",
      parallel: { tp: 2, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 2 },
    };
    const candidate = estimateCandidate({ scene, deviceId: "nvidia-h100-sxm-80gb" });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.opCosts.some((op) => op.kind === "linear_attention")).toBe(true);
    expect(candidate.opCosts.some((op) => op.kind === "attention_gqa")).toBe(true);
  }, 30000);

  it("models Qwen3.5 dense and MoE configs with output gating", () => {
    const dense = getModel("qwen3.5-27b")!;
    expect(dense.ffn).toBe("dense");
    expect(dense.numLayers).toBe(64);
    expect(dense.qGate).toBe(true);
    expect(dense.attentionLayerTypes?.filter((kind) => kind === "full")).toHaveLength(16);
    expect(dense.attentionLayerTypes?.filter((kind) => kind === "linear")).toHaveLength(48);

    const moe = getModel("qwen3.5-35b-a3b")!;
    expect(moe.ffn).toBe("moe");
    expect(moe.experts).toBe(256);
    expect(moe.topK).toBe(8);
    expect(moe.attentionLayerTypes?.filter((kind) => kind === "full")).toHaveLength(10);
    expect(moe.attentionLayerTypes?.filter((kind) => kind === "linear")).toHaveLength(30);

    const flagship = getModel("qwen3.5-397b-a17b")!;
    expect(flagship.experts).toBe(512);
    expect(flagship.topK).toBe(10);
    expect(flagship.attentionLayerTypes?.filter((kind) => kind === "full")).toHaveLength(15);

    const scene = {
      ...createRealScene(),
      modelId: "qwen3.5-27b",
      parallel: { tp: 8, pp: 1, dp: 1, pcp: 1, dcp: 1, ep: 1 },
      workload: { prompt: 512, output: 32, batchPerReplica: 1, arrivalRps: 0 },
    };
    const candidate = estimateCandidate({ scene, deviceId: "nvidia-h100-sxm-80gb" });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.opCosts.some((op) => op.kind === "linear_attention")).toBe(true);
    expect(candidate.opCosts.some((op) => op.kind === "attention_gqa")).toBe(true);
    expect(candidate.opCosts.some((op) => op.kind === "attn_gate")).toBe(true);
  }, 30000);

  it("validates imported custom hardware definitions", () => {
    const device = importDevice({
      id: "test-accelerator",
      name: "Test Accelerator",
      memoryBytes: 96e9,
      denseFlops: 500e12,
      hbmBw: 3e12,
      supportedDtypes: ["BF16", "FP16", "FP8", "MXFP4"],
      dtypePeak: { FP8: 900e12 },
    });
    expect(device.id).toBe("custom-device-test-accelerator");
    expect(device.support).toBe("partial");
    expect(device.dtypePeak.BF16).toBe(500e12);
    expect(device.dtypePeak.FP8).toBe(900e12);
    expect(device.dtypePeak.MXFP4).toBeUndefined();
    expect(device.calibration?.status).toBe("estimated");

    const topology = importTopology({
      id: "test-cluster",
      name: "Test Cluster",
      cards: 16,
      cardsPerDomain: 8,
      intraBw: 400e9,
      interBw: 50e9,
    });
    expect(topology.id).toBe("custom-topology-test-cluster");
    expect(topology.cardsPerDomain).toBe(8);
    expect(topology.interBw).toBe(50e9);
    expect(() =>
      importTopology({ id: "bad", cards: 16, cardsPerDomain: 6, intraBw: 1e9 }),
    ).toThrow();
  });

  it("registers, bundles and removes custom hardware", () => {
    const imported = importHardware({
      devices: [
        {
          id: "crud-device",
          name: "CRUD Device",
          memoryBytes: 32e9,
          denseFlops: 100e12,
          hbmBw: 1e12,
          supportedDtypes: ["BF16", "FP16", "FP8"],
        },
      ],
      topologies: [
        {
          id: "crud-topology",
          name: "CRUD Topology",
          cards: 8,
          cardsPerDomain: 8,
          intraBw: 400e9,
        },
      ],
    });
    expect(imported.devices).toHaveLength(1);
    expect(imported.topologies).toHaveLength(1);
    expect(getDevice(imported.devices[0].id)?.name).toBe("CRUD Device");
    expect(getTopology(imported.topologies[0].id)?.cards).toBe(8);
    const bundle = customHardwareBundle();
    expect(bundle.devices.some((device) => device.id === imported.devices[0].id)).toBe(true);
    expect(removeCustomDevice(imported.devices[0].id)).toBe(true);
    expect(removeCustomTopology(imported.topologies[0].id)).toBe(true);
    expect(getDevice(imported.devices[0].id)).toBeUndefined();
    expect(getTopology(imported.topologies[0].id)).toBeUndefined();
  });

  it("round-trips a custom hardware asset bundle", () => {
    const imported = importHardware({
      devices: [
        {
          id: "bundle-device",
          name: "Bundle Device",
          memoryBytes: 64e9,
          denseFlops: 200e12,
          hbmBw: 2e12,
          supportedDtypes: ["BF16", "FP16"],
        },
      ],
    });
    const bundle = exportAssetBundle();
    expect(bundle.devices.some((device) => device.id === imported.devices[0].id)).toBe(true);
    removeCustomDevice(imported.devices[0].id);
    expect(getDevice(imported.devices[0].id)).toBeUndefined();
    const restored = importAssetBundle(bundle);
    expect(restored.devices).toBeGreaterThanOrEqual(1);
    expect(getDevice(imported.devices[0].id)?.name).toBe("Bundle Device");
    removeCustomDevice(imported.devices[0].id);
  });

  it("scans the three real devices", () => {
    const scene = {
      ...createRealScene(),
      devices: ["nvidia-h100-sxm-80gb", "nvidia-h200-sxm-141gb", "nvidia-b200-sxm-192gb"],
      topologyId: "nvidia-cluster-1024",
    };
    const result = scanScene(scene, { maxCandidates: 9 });
    expect(result.candidates.length).toBeGreaterThan(0);
    const devices = new Set(result.candidates.map((candidate) => candidate.deviceId));
    expect(devices.size).toBe(3);
  }, 30000);
});
