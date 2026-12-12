#!/usr/bin/env node
/**
 * Offline efficiency calibration.
 *
 * Input JSON:
 * {
 *   "deviceId": "chip-x",
 *   "samples": [
 *     { "id": "gemm-1", "shape": "M=...", "deviceUs": 12.3,
 *       "computeUs": 8, "hbmUs": 12, "l2Us": 10, "fixedUs": 1.5,
 *       "split": "train" }
 *   ]
 * }
 *
 * Output is a versioned efficiency profile. The tool never changes runtime
 * predictions by itself; a human must review and import the file explicitly.
 */
import fs from "node:fs";
import process from "node:process";

function parseArgs(argv) {
  const args = { input: "", output: "", version: "calibrated-v1", help: false };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (key === "--help" || key === "-h") args.help = true;
    else if (key === "--input" || key === "-i") args.input = argv[++i];
    else if (key === "--output" || key === "-o") args.output = argv[++i];
    else if (key === "--version" || key === "-v") args.version = argv[++i];
  }
  return args;
}

function median(values) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function percentile(values, p) {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1)];
}

function metrics(samples, computeE, hbmE, l2E) {
  const errors = [];
  let bias = 0;
  for (const sample of samples) {
    const predicted =
      sample.fixedUs +
      Math.max(
        sample.computeUs / computeE,
        sample.hbmUs / hbmE,
        sample.l2Us / l2E,
      );
    const error = (predicted - sample.deviceUs) / sample.deviceUs;
    errors.push(Math.abs(error));
    bias += error;
  }
  const ape = errors.reduce((sum, value) => sum + value, 0) / Math.max(1, errors.length);
  return {
    count: samples.length,
    medianApe: median(errors),
    p90Ape: percentile(errors, 90),
    meanApe: ape,
    bias: errors.length ? bias / errors.length : 0,
  };
}

const args = parseArgs(process.argv.slice(2));
if (args.help || !args.input || !args.output) {
  console.log(
    "Usage: node tools/calibrate.mjs --input samples.json --output efficiency.json [--version calibrated-v1]",
  );
  process.exit(args.help ? 0 : 1);
}

const raw = JSON.parse(fs.readFileSync(args.input, "utf8"));
const samples = Array.isArray(raw) ? raw : raw.samples;
if (!Array.isArray(samples) || samples.length === 0) {
  console.error("samples 为空");
  process.exit(1);
}
const valid = [];
for (const sample of samples) {
  if (
    typeof sample.deviceUs !== "number" ||
    sample.deviceUs <= 0 ||
    typeof sample.computeUs !== "number" ||
    typeof sample.hbmUs !== "number" ||
    typeof sample.l2Us !== "number" ||
    typeof sample.fixedUs !== "number"
  ) {
    continue;
  }
  valid.push({ ...sample, split: sample.split === "holdout" ? "holdout" : "train" });
}
if (valid.length === 0) {
  console.error("没有有效样本（需要 deviceUs>0 与 computeUs/hbmUs/l2Us/fixedUs）");
  process.exit(1);
}
const train = valid.filter((sample) => sample.split === "train");
const holdout = valid.filter((sample) => sample.split === "holdout");
if (train.length === 0) {
  console.error("没有 train 样本");
  process.exit(1);
}

const grid = [];
for (let i = 6; i <= 20; i++) grid.push(i / 20);
let best = { compute: 1, hbm: 1, l2: 1, score: Infinity, medianApe: Infinity };
for (const compute of grid) {
  for (const hbm of grid) {
    for (const l2 of grid) {
      const m = metrics(train, compute, hbm, l2);
      const score = m.medianApe + m.meanApe * 0.1;
      if (score < best.score) {
        best = { compute, hbm, l2, score, medianApe: m.medianApe };
      }
    }
  }
}

const trainMetrics = metrics(train, best.compute, best.hbm, best.l2);
const holdoutMetrics = metrics(holdout, best.compute, best.hbm, best.l2);
const profile = {
  id: args.version,
  label: `离线校准 ${args.version}`,
  compute: best.compute,
  vector: best.compute,
  hbm: best.hbm,
  l2: best.l2,
  network: 1,
  host: 1,
  assumed: false,
  source: `tools/calibrate.mjs: ${args.input}`,
  deviceId: raw.deviceId ?? "unknown",
  metrics: {
    train: trainMetrics,
    holdout: holdoutMetrics,
    grid: { compute: grid, hbm: grid, l2: grid },
  },
  notes: [
    "仅拟合 compute/HBM/L2 效率，未拟合启动、网络与主机。",
    "按 shape 分组留出验证；没有逐 shape 预测表。",
    "超过物理上限的效率应人工审计，不应直接导入。",
  ],
};
fs.writeFileSync(args.output, JSON.stringify(profile, null, 2));
console.log(
  `wrote ${args.output}: compute=${best.compute} hbm=${best.hbm} l2=${best.l2} ` +
    `train median APE=${(trainMetrics.medianApe * 100).toFixed(1)}% ` +
    `holdout median APE=${(holdoutMetrics.medianApe * 100).toFixed(1)}%`,
);
