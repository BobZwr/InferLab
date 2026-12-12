import { describe, expect, it } from "vitest";
import { createRealScene, getDevice, getModel, listDevices, listModels, listTopologies, buildPreset, PENDING_MODELS } from "../../src/catalog";
import { estimateCandidate, scanScene } from "../../src/core/engine";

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
    expect(calibrated).toHaveLength(10);
    expect(calibrated.filter((device) => device.calibration?.status === "datasheet")).toHaveLength(8);
    expect(calibrated.filter((device) => device.calibration?.status === "estimated")).toHaveLength(2);
    expect(calibrated.every((device) => device.calibration?.efficiencyStatus === "assumed")).toBe(true);
    expect(listTopologies().every((topology) => topology.support === "partial")).toBe(true);
  });

  it("builds DeepSeek-V4.1 native, W8A8 and FP4 presets", () => {
    const native = buildPreset("deepseek-v4.1-flash-native", createRealScene());
    const w8a8 = buildPreset("deepseek-v4.1-flash-w8a8", createRealScene());
    const fp4 = buildPreset("deepseek-v4.1-flash-fp4", createRealScene());
    expect(native.modelId).toBe("deepseek-v4.1-flash");
    expect(native.precision.w).toBe("BF16");
    expect(w8a8.precision.w).toBe("INT8");
    expect(fp4.precision.w).toBe("MXFP4");
    expect(fp4.devices).toEqual(["nvidia-b200-sxm-192gb"]);
    expect(native.parallel.ep).toBe(32);
    expect(native.parallel.tp * native.parallel.dp).toBe(32);
    expect(native.topologyId).toBe("nvidia-cluster-1024");
    const nativeCandidate = estimateCandidate({ scene: native, deviceId: native.devices[0] });
    const w8a8Candidate = estimateCandidate({ scene: w8a8, deviceId: w8a8.devices[0] });
    const fp4Candidate = estimateCandidate({ scene: fp4, deviceId: fp4.devices[0] });
    expect(nativeCandidate.status).not.toBe("INVALID");
    expect(w8a8Candidate.status).not.toBe("INVALID");
    expect(fp4Candidate.status).not.toBe("INVALID");
    expect(nativeCandidate.peakBytes).not.toBeNull();
    expect(w8a8Candidate.peakBytes).not.toBeNull();
    expect(fp4Candidate.peakBytes).not.toBeNull();
    expect(w8a8Candidate.peakBytes!).toBeLessThan(nativeCandidate.peakBytes!);
    expect(fp4Candidate.peakBytes!).toBeLessThan(w8a8Candidate.peakBytes!);
  }, 30000);
  it("loads the default DeepSeek-V4.1 + NVIDIA scene", () => {
    const scene = createRealScene();
    const model = getModel(scene.modelId);
    expect(model?.numLayers).toBe(40);
    expect(model?.hidden).toBe(5120);
    expect(getDevice(scene.devices[0])?.memoryLabel).toBe("80 GB");
    const candidate = estimateCandidate({ scene, deviceId: scene.devices[0] });
    expect(candidate.status).not.toBe("INVALID");
    expect(candidate.status).not.toBe("UNKNOWN");
    expect(candidate.opCosts.length).toBeGreaterThan(100);
    expect(candidate.peakBytes).not.toBeNull();
    expect(candidate.peakBytes!).toBeLessThan(80e9);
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

  it("scans the three real devices", () => {
    const scene = createRealScene();
    const result = scanScene(scene, { maxCandidates: 9 });
    expect(result.candidates.length).toBeGreaterThan(0);
    const devices = new Set(result.candidates.map((candidate) => candidate.deviceId));
    expect(devices.size).toBe(3);
  }, 30000);
});
