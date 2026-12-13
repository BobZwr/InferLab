import type { DeviceCalibration, DeviceSpec } from "../schema/types";
import { EFFICIENCIES } from "./profiles";

const GiB = 2 ** 30;
const MiB = 2 ** 20;

const assumed = EFFICIENCIES["assumed-v1"];

export const DEVICES: Record<string, DeviceSpec> = {
  "toy-chip-v1": {
    id: "toy-chip-v1",
    name: "Toy Chip 16G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 16 * GiB,
    denseFlops: 10e12,
    vectorFlops: 1e12,
    hbmBw: 500e9,
    l2Bytes: 4 * MiB,
    l2Bw: 2e12,
    units: 8,
    tile: { m: 64, n: 64, k: 32 },
    launchS: 1.5e-6,
    dtypePeak: { BF16: 10e12, FP16: 10e12, FP8: 20e12 },
    supportedDtypes: ["BF16", "FP16", "FP8"],
    nativeDtypes: ["BF16", "FP16", "FP8"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "toy fixture 最小设备定义",
  },
  "toy-chip-v2": {
    id: "toy-chip-v2",
    name: "Toy Chip 32G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 32 * GiB,
    denseFlops: 20e12,
    vectorFlops: 2e12,
    hbmBw: 800e9,
    l2Bytes: 8 * MiB,
    l2Bw: 3e12,
    units: 16,
    tile: { m: 128, n: 128, k: 32 },
    launchS: 1.5e-6,
    dtypePeak: { BF16: 20e12, FP16: 20e12, FP8: 40e12 },
    supportedDtypes: ["BF16", "FP16", "FP8"],
    nativeDtypes: ["BF16", "FP16", "FP8"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成对照设备；不是任何真实 SKU",
  },
  "toy-chip-v3": {
    id: "toy-chip-v3",
    name: "Toy Chip 8G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 8 * GiB,
    denseFlops: 5e12,
    vectorFlops: 0.5e12,
    hbmBw: 300e9,
    l2Bytes: 2 * MiB,
    l2Bw: 1e12,
    units: 4,
    tile: { m: 64, n: 64, k: 32 },
    launchS: 2e-6,
    dtypePeak: { BF16: 5e12, FP16: 5e12 },
    supportedDtypes: ["BF16", "FP16"],
    nativeDtypes: ["BF16", "FP16"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成小显存设备；用于 OOM 与回退路径",
  },
  "toy-chip-v4": {
    id: "toy-chip-v4",
    name: "Toy Chip FP4",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 24 * GiB,
    denseFlops: 15e12,
    vectorFlops: 1.5e12,
    hbmBw: 900e9,
    l2Bytes: 6 * MiB,
    l2Bw: 2.5e12,
    units: 12,
    tile: { m: 128, n: 128, k: 64 },
    launchS: 1.2e-6,
    dtypePeak: { BF16: 15e12, FP16: 15e12, FP8: 30e12, MXFP4: 60e12, FP4: 60e12 },
    supportedDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    nativeDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成低精度设备；用于精度回退与矩阵演示",
  },
  "toy-chip-v5": {
    id: "toy-chip-v5",
    name: "Toy Chip 64G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 64 * GiB,
    denseFlops: 40e12,
    vectorFlops: 4e12,
    hbmBw: 1.2e12,
    l2Bytes: 16 * MiB,
    l2Bw: 6e12,
    units: 32,
    tile: { m: 128, n: 128, k: 64 },
    launchS: 1.2e-6,
    dtypePeak: { BF16: 40e12, FP16: 40e12, FP8: 80e12, MXFP4: 160e12, FP4: 160e12 },
    supportedDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    nativeDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成大显存设备；用于大 batch 与长上下文对照",
  },
  "toy-chip-v6": {
    id: "toy-chip-v6",
    name: "Toy Chip 12G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 12 * GiB,
    denseFlops: 8e12,
    vectorFlops: 0.8e12,
    hbmBw: 400e9,
    l2Bytes: 2 * MiB,
    l2Bw: 1.2e12,
    units: 6,
    tile: { m: 64, n: 64, k: 32 },
    launchS: 2.5e-6,
    dtypePeak: { BF16: 8e12, FP16: 8e12 },
    supportedDtypes: ["BF16", "FP16"],
    nativeDtypes: ["BF16", "FP16"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成中端设备；用于 launch 与显存折中",
  },
  "toy-chip-v7": {
    id: "toy-chip-v7",
    name: "Toy Chip 48G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 48 * GiB,
    denseFlops: 30e12,
    vectorFlops: 3e12,
    hbmBw: 1e12,
    l2Bytes: 12 * MiB,
    l2Bw: 4e12,
    units: 24,
    tile: { m: 128, n: 128, k: 32 },
    launchS: 1.5e-6,
    dtypePeak: { BF16: 30e12, FP16: 30e12, FP8: 60e12, MXFP4: 120e12, FP4: 120e12 },
    supportedDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    nativeDtypes: ["BF16", "FP16", "FP8", "MXFP4", "FP4"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成高带宽设备；用于 P/D 异构与链路对照",
  },
  "toy-chip-v8": {
    id: "toy-chip-v8",
    name: "Toy Chip 4G",
    vendor: "Synthetic",
    revision: "synthetic-1",
    memoryBytes: 4 * GiB,
    denseFlops: 2e12,
    vectorFlops: 0.25e12,
    hbmBw: 150e9,
    l2Bytes: 1 * MiB,
    l2Bw: 500e9,
    units: 2,
    tile: { m: 32, n: 32, k: 16 },
    launchS: 3e-6,
    dtypePeak: { BF16: 2e12, FP16: 2e12 },
    supportedDtypes: ["BF16", "FP16"],
    nativeDtypes: ["BF16", "FP16"],
    efficiency: assumed,
    verified: false,
    support: "synthetic",
    source: "合成小显存设备；用于 OOM 与拒绝路径",
  },
  "nvidia-h100-sxm-80gb": {"id":"nvidia-h100-sxm-80gb","name":"NVIDIA H100 SXM 80GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":80000000000,"memoryLabel":"80 GB","denseFlops":989500000000000,"vectorFlops":67000000000000,"hbmBw":3350000000000,"l2Bytes":52428800,"l2Bw":5500000000000,"units":132,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":989500000000000,"FP16":989500000000000,"FP8":1979000000000000,"INT8":1979000000000000},"supportedDtypes":["BF16","FP16","FP8","INT8"],"nativeDtypes":["BF16","FP16","FP8","INT8"],"source":"NVIDIA H100 datasheet; BF16/FP8 dense = half of published sparse. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-h200-sxm-141gb": {"id":"nvidia-h200-sxm-141gb","name":"NVIDIA H200 SXM 141GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":141000000000,"memoryLabel":"141 GB","denseFlops":989500000000000,"vectorFlops":67000000000000,"hbmBw":4800000000000,"l2Bytes":52428800,"l2Bw":5500000000000,"units":132,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":989500000000000,"FP16":989500000000000,"FP8":1979000000000000,"INT8":1979000000000000},"supportedDtypes":["BF16","FP16","FP8","INT8"],"nativeDtypes":["BF16","FP16","FP8","INT8"],"source":"NVIDIA H200 datasheet; BF16/FP8 dense = half of published sparse. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-b200-sxm-192gb": {"id":"nvidia-b200-sxm-192gb","name":"NVIDIA B200 SXM 192GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":192000000000,"memoryLabel":"192 GB","denseFlops":2250000000000000,"vectorFlops":75000000000000,"hbmBw":8000000000000,"l2Bytes":132120576,"l2Bw":12000000000000,"units":148,"tile":{"m":128,"n":128,"k":64},"launchS":0.0000015,"dtypePeak":{"BF16":2250000000000000,"FP16":2250000000000000,"FP8":4500000000000000,"FP4":9000000000000000,"MXFP4":9000000000000000,"INT8":4500000000000000},"supportedDtypes":["BF16","FP16","FP8","FP4","MXFP4","INT8"],"nativeDtypes":["BF16","FP16","FP8","FP4","MXFP4","INT8"],"source":"NVIDIA B200/HGX page; BF16/FP8 dense = half of published sparse. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-a100-sxm-80gb": {"id":"nvidia-a100-sxm-80gb","name":"NVIDIA A100 SXM 80GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":80000000000,"memoryLabel":"80 GB","denseFlops":312000000000000,"vectorFlops":19500000000000,"hbmBw":2039000000000,"l2Bytes":41943040,"l2Bw":4500000000000,"units":108,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":312000000000000,"FP16":312000000000000,"INT8":624000000000000},"supportedDtypes":["BF16","FP16","INT8"],"nativeDtypes":["BF16","FP16","INT8"],"source":"NVIDIA A100 datasheet; no FP8 path. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-l40s-48gb": {"id":"nvidia-l40s-48gb","name":"NVIDIA L40S 48GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":48000000000,"memoryLabel":"48 GB","denseFlops":362050000000000,"vectorFlops":91600000000000,"hbmBw":864000000000,"l2Bytes":100663296,"l2Bw":4000000000000,"units":142,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":362050000000000,"FP16":362050000000000,"FP8":733000000000000,"INT8":733000000000000},"supportedDtypes":["BF16","FP16","FP8","INT8"],"nativeDtypes":["BF16","FP16","FP8","INT8"],"source":"NVIDIA L40S datasheet; dense Tensor Core figures. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-rtx-4090-24gb": {"id":"nvidia-rtx-4090-24gb","name":"NVIDIA RTX 4090 24GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":24000000000,"memoryLabel":"24 GB","denseFlops":165200000000000,"vectorFlops":82600000000000,"hbmBw":1008000000000,"l2Bytes":75497472,"l2Bw":3000000000000,"units":128,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":165200000000000,"FP16":165200000000000,"FP8":330400000000000,"INT8":330400000000000},"supportedDtypes":["BF16","FP16","FP8","INT8"],"nativeDtypes":["BF16","FP16","FP8","INT8"],"source":"NVIDIA RTX 4090 datasheet; dense = half of published sparse. L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "nvidia-h20-96gb": {"id":"nvidia-h20-96gb","name":"NVIDIA H20 96GB","vendor":"NVIDIA","revision":"public-spec-2024","memoryBytes":96000000000,"memoryLabel":"96 GB","denseFlops":148000000000000,"vectorFlops":44000000000000,"hbmBw":4000000000000,"l2Bytes":52428800,"l2Bw":5500000000000,"units":78,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000015,"dtypePeak":{"BF16":148000000000000,"FP16":148000000000000,"FP8":296000000000000,"INT8":296000000000000},"supportedDtypes":["BF16","FP16","FP8","INT8"],"nativeDtypes":["BF16","FP16","FP8","INT8"],"source":"NVIDIA H20 public spec; L2/units/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "huawei-ascend-910b-64gb": {"id":"huawei-ascend-910b-64gb","name":"Huawei Ascend 910B 64GB","vendor":"Huawei","revision":"public-spec-800T-A2","memoryBytes":64000000000,"memoryLabel":"64 GB","denseFlops":280000000000000,"vectorFlops":40000000000000,"hbmBw":800000000000,"l2Bytes":134217728,"l2Bw":3000000000000,"units":32,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000035,"dtypePeak":{"BF16":280000000000000,"FP16":280000000000000,"INT8":560000000000000},"supportedDtypes":["BF16","FP16","INT8"],"nativeDtypes":["BF16","FP16","INT8"],"source":"Huawei Atlas 800T A2 public figure: 2.24 PFLOPS FP16 per 8-NPU server => 280 TFLOPS/NPU; 64GB HBM2e, 800GB/s. SKU varies; L2/units/tile/vector/launch estimated.","efficiency":assumed,"verified":false,"support":"partial"},
  "huawei-ascend-910c-128gb": {"id":"huawei-ascend-910c-128gb","name":"Huawei Ascend 910C 128GB","vendor":"Huawei","revision":"public-spec-900-A3","memoryBytes":128000000000,"memoryLabel":"128 GB","denseFlops":780000000000000,"vectorFlops":80000000000000,"hbmBw":3200000000000,"l2Bytes":268435456,"l2Bw":8000000000000,"units":64,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000035,"dtypePeak":{"BF16":780000000000000,"FP16":780000000000000,"INT8":1560000000000000},"supportedDtypes":["BF16","FP16","INT8"],"nativeDtypes":["BF16","FP16","INT8"],"source":"Huawei Atlas 900 A3 SuperPoD public figures; dual-die 910C class. Exact SKU, FP8 path and L2/units/tile/vector/launch need vendor confirmation.","efficiency":assumed,"verified":false,"support":"partial"},
  "huawei-ascend-910c-die-64gb": {"id":"huawei-ascend-910c-die-64gb","name":"Huawei Ascend 910C · 1 die 64GB","vendor":"Huawei","revision":"public-spec-900-A3-die","memoryBytes":64000000000,"memoryLabel":"64 GB / die","denseFlops":390000000000000,"vectorFlops":40000000000000,"hbmBw":1600000000000,"l2Bytes":134217728,"l2Bw":4000000000000,"units":32,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000035,"dtypePeak":{"BF16":390000000000000,"FP16":390000000000000,"INT8":780000000000000},"supportedDtypes":["BF16","FP16","INT8"],"nativeDtypes":["BF16","FP16","INT8"],"source":"910C dual-die package split into two logical dies: memory/HBM/compute/L2/units = package/2. Package figures from Atlas 900 A3; die-level resource split is derived, not a vendor SKU.","efficiency":assumed,"verified":false,"support":"partial"},
  "huawei-ascend-950dt-96gb": {"id":"huawei-ascend-950dt-96gb","name":"Huawei Ascend 950DT 96GB","vendor":"Huawei","revision":"atlas-650e","memoryBytes":96000000000,"memoryLabel":"96 GB","denseFlops":425000000000000,"vectorFlops":50000000000000,"hbmBw":4000000000000,"l2Bytes":134217728,"l2Bw":8000000000000,"units":64,"tile":{"m":128,"n":128,"k":32},"launchS":0.0000021,"dtypePeak":{"BF16":425000000000000,"FP16":425000000000000,"FP8":804000000000000,"INT8":804000000000000,"FP4":1561000000000000,"MXFP4":1561000000000000},"supportedDtypes":["BF16","FP16","FP8","INT8","FP4","MXFP4"],"nativeDtypes":["BF16","FP16","FP8","INT8","FP4","MXFP4"],"source":"Huawei Atlas 650E (8x Ascend 950DT) page: 768GB total => 96GB/NPU, 4.0TB/s/NPU, 3.40 PFLOPS FP16/BF16, 6.43 PFLOPS FP8, 12.48 PFLOPS FP4 per system; divided by 8. L2/units/tile/vector estimated.","efficiency":assumed,"verified":false,"support":"partial"},
};

const CALIBRATIONS: Record<string, DeviceCalibration> = {
  "nvidia-h100-sxm-80gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8)",
      "hbmBw",
      "units",
      "l2Bytes",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bw",
      "vectorFlops",
      "tile",
      "launchS",
      "dtypePeak(INT8)"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/h100/"
    ],
    "notes": [
      "BF16/FP8 dense = official sparse / 2.",
      "Efficiency and launch are not measured; expected mode uses assumed-v1."
    ]
  },
  "nvidia-h200-sxm-141gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8)",
      "hbmBw",
      "units",
      "l2Bytes",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bw",
      "vectorFlops",
      "tile",
      "launchS",
      "dtypePeak(INT8)"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/h200/"
    ],
    "notes": [
      "BF16/FP8 dense = official sparse / 2; H200 keeps H100 compute.",
      "Efficiency and launch are not measured."
    ]
  },
  "nvidia-b200-sxm-192gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8/FP4)",
      "hbmBw",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS",
      "dtypePeak(INT8)"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/b200/"
    ],
    "notes": [
      "Per-GPU dense derived from HGX 8-GPU sparse totals.",
      "L2/SMs/tile/launch are estimates."
    ]
  },
  "nvidia-a100-sxm-80gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/INT8)",
      "hbmBw",
      "units",
      "l2Bytes",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bw",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/a100/"
    ],
    "notes": [
      "No FP8 path; dense BF16/FP16 312 TFLOPS, INT8 624 TOPS.",
      "Efficiency not measured."
    ]
  },
  "nvidia-l40s-48gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8/INT8)",
      "hbmBw",
      "units",
      "l2Bytes",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bw",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/l40s/"
    ],
    "notes": [
      "Dense Tensor Core values from official page; efficiency not measured."
    ]
  },
  "nvidia-rtx-4090-24gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8/INT8)",
      "hbmBw",
      "units",
      "l2Bytes",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bw",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/"
    ],
    "notes": [
      "Dense = official sparse / 2.",
      "Efficiency not measured."
    ]
  },
  "nvidia-h20-96gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8/INT8)",
      "hbmBw",
      "supportedDtypes"
    ],
    "estimatedFields": [
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://www.nvidia.com/en-us/data-center/h20/"
    ],
    "notes": [
      "Public H20 specification; exact SKU/clock may vary.",
      "Efficiency not measured."
    ]
  },
  "huawei-ascend-910b-64gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "estimated",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "hbmBw",
      "denseFlops(BF16/FP16 derived from Atlas 800T A2)"
    ],
    "estimatedFields": [
      "dtypePeak(INT8)",
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a2"
    ],
    "notes": [
      "280 TFLOPS = 2.24 PFLOPS FP16 per 8-NPU server / 8.",
      "910B SKU variants differ; treat memory/bandwidth as approximate until SKU datasheet is supplied."
    ]
  },
  "huawei-ascend-910c-128gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "estimated",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "hbmBw"
    ],
    "estimatedFields": [
      "denseFlops(BF16/FP16)",
      "dtypePeak(INT8)",
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod"
    ],
    "notes": [
      "Public 910C/Atlas 900 A3 figures vary by source; current compute is conservative and marked estimated.",
      "FP8 path is not claimed."
    ]
  },
  "huawei-ascend-910c-die-64gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "estimated",
    "verifiedFields": [
      "memoryBytes(package/2)",
      "memoryLabel",
      "hbmBw(package/2)",
      "denseFlops(BF16/FP16 package/2)"
    ],
    "estimatedFields": [
      "dtypePeak(INT8)",
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod"
    ],
    "notes": [
      "Logical die = half of a dual-die 910C package: 64 GB, 1.6 TB/s, 390 TF BF16, 780 TOPS INT8.",
      "Die-level split and L2/units/tile/vector/launch are derived estimates, not a vendor SKU.",
      "FP8 path is not claimed."
    ]
  },
  "huawei-ascend-950dt-96gb": {
    "efficiencyProfileId": "assumed-v1",
    "efficiencyStatus": "assumed",
    "status": "datasheet",
    "verifiedFields": [
      "memoryBytes",
      "memoryLabel",
      "hbmBw",
      "denseFlops(BF16/FP16)",
      "dtypePeak(BF16/FP16/FP8/FP4/INT8)"
    ],
    "estimatedFields": [
      "l2Bytes",
      "l2Bw",
      "units",
      "vectorFlops",
      "tile",
      "launchS"
    ],
    "sourceUrls": [
      "https://www.hiascend.com/hardware/ai-server"
    ],
    "notes": [
      "Atlas 650E: 768GB/8=96GB, 4.0TB/s, 3.40 PFLOPS FP16, 6.43 PFLOPS FP8, 12.48 PFLOPS FP4 per system; divided by 8.",
      "L2/units/tile/vector/launch estimated."
    ]
  }
} as Record<string, DeviceCalibration>;
for (const [id, calibration] of Object.entries(CALIBRATIONS)) {
  const device = DEVICES[id];
  if (device) device.calibration = calibration;
}

export function getDevice(id: string): DeviceSpec | undefined {
  return DEVICES[id];
}

export function listDevices(): DeviceSpec[] {
  return Object.values(DEVICES)
    .filter((device) => device.support !== "synthetic")
    .sort((a, b) => a.name.localeCompare(b.name));
}
