import { describe, expect, it } from "vitest";
import { createRealScene, getDevice, getModel, listDevices, listModels, listTopologies, buildPreset, PENDING_MODELS } from "../../src/catalog";
import { estimateCandidate, scanScene } from "../../src/core/engine";

describe("real assets", () => {
  it("exposes only real assets in the selectable catalog", () => {
    expect(listModels().every((model) => model.support !== "synthetic")).toBe(true);
    expect(listDevices().every((device) => device.support !== "synthetic")).toBe(true);
    expect(listTopologies().every((topology) => topology.support !== "synthetic")).toBe(true);
    expect(listModels().length).toBeGreaterThanOrEqual(2);
    expect(listModels().some((model) => model.id === "deepseek-v4.1-flash")).toBe(true);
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

  it("builds DeepSeek-V4.1 native and W8A8 presets", () => {
    const native = buildPreset("deepseek-v4.1-flash-native", createRealScene());
    const w8a8 = buildPreset("deepseek-v4.1-flash-w8a8", createRealScene());
    expect(native.modelId).toBe("deepseek-v4.1-flash");
    expect(native.precision.w).toBe("BF16");
    expect(w8a8.precision.w).toBe("INT8");
    expect(native.parallel.ep).toBe(32);
    expect(native.parallel.tp * native.parallel.dp).toBe(32);
    expect(native.topologyId).toBe("nvidia-cluster-1024");
    const nativeCandidate = estimateCandidate({ scene: native, deviceId: native.devices[0] });
    const w8a8Candidate = estimateCandidate({ scene: w8a8, deviceId: w8a8.devices[0] });
    expect(nativeCandidate.status).not.toBe("INVALID");
    expect(w8a8Candidate.status).not.toBe("INVALID");
    expect(nativeCandidate.peakBytes).not.toBeNull();
    expect(w8a8Candidate.peakBytes).not.toBeNull();
    expect(w8a8Candidate.peakBytes!).toBeLessThan(nativeCandidate.peakBytes!);
  }, 30000);
  it("loads the default Llama + NVIDIA scene", () => {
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

  it("scans the three real devices", () => {
    const scene = createRealScene();
    const result = scanScene(scene, { maxCandidates: 9 });
    expect(result.candidates.length).toBeGreaterThan(0);
    const devices = new Set(result.candidates.map((candidate) => candidate.deviceId));
    expect(devices.size).toBe(3);
  }, 30000);
});
