import Papa from "papaparse";
import type { BenchmarkRow, MeasuredComparison } from "../schema/types";
import { ErrorCodes, EstimatorError } from "../schema/errors";

export interface MeasuredIssue {
  line: number;
  message: string;
}

export interface MeasuredParseResult {
  rows: BenchmarkRow[];
  issues: MeasuredIssue[];
  sourceFormat: "json" | "csv";
}

function num(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value.trim());
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function str(value: unknown, fallback = ""): string {
  return typeof value === "string" && value.trim() !== "" ? value.trim() : fallback;
}

function normalizeRow(raw: Record<string, unknown>): BenchmarkRow | string {
  const deviceUs = num(raw.deviceUs);
  if (deviceUs === null || deviceUs <= 0) return "deviceUs 必须大于 0";
  const eagerUs = num(raw.eagerUs);
  const opId = str(raw.opId);
  if (!opId) return "缺少 opId";
  return {
    deviceId: str(raw.deviceId, "unknown"),
    revision: str(raw.revision, "unknown"),
    driver: str(raw.driver, "unknown"),
    backend: str(raw.backend, "unknown"),
    opId,
    shape: str(raw.shape, "unknown"),
    dtype: str(raw.dtype, "unknown"),
    layout: str(raw.layout, "unknown"),
    ranks: num(raw.ranks) ?? 1,
    warmup: num(raw.warmup) ?? 0,
    repeats: num(raw.repeats) ?? 0,
    statistic: str(raw.statistic, "mean"),
    deviceUs,
    eagerUs: eagerUs !== null && eagerUs > 0 ? eagerUs : null,
    source: str(raw.source, "unknown"),
    date: str(raw.date, ""),
  };
}

const MAX_MEASURED_ROWS = 20_000;

function assertRowLimit(rows: BenchmarkRow[], issues: MeasuredIssue[]): void {
  if (rows.length + issues.length > MAX_MEASURED_ROWS) {
    throw new EstimatorError(
      ErrorCodes.traceParse,
      "measured.rows",
      `行数 ${rows.length + issues.length} 超过上限 ${MAX_MEASURED_ROWS}`,
    );
  }
}

export function parseBenchmarkText(text: string): MeasuredParseResult {
  const clean = text.replace(/^\uFEFF/, "").trim();
  if (!clean) throw new EstimatorError(ErrorCodes.traceEmpty, "measured", "基准文件为空");
  if (clean.startsWith("[") || clean.startsWith("{")) {
    let data: unknown;
    try {
      data = JSON.parse(clean);
    } catch (error) {
      throw new EstimatorError(ErrorCodes.traceParse, "measured.json", String(error));
    }
    const array = Array.isArray(data) ? data : [data];
    const rows: BenchmarkRow[] = [];
    const issues: MeasuredIssue[] = [];
    array.forEach((item, index) => {
      if (typeof item !== "object" || item === null) {
        issues.push({ line: index + 1, message: "行不是对象" });
        return;
      }
      const normalized = normalizeRow(item as Record<string, unknown>);
      if (typeof normalized === "string") issues.push({ line: index + 1, message: normalized });
      else rows.push(normalized);
    });
    assertRowLimit(rows, issues);
    return { rows, issues, sourceFormat: "json" };
  }
  const parsed = Papa.parse<Record<string, unknown>>(clean, {
    header: true,
    skipEmptyLines: true,
    transformHeader: (header) => header.replace(/^\uFEFF/, "").trim(),
  });
  const rows: BenchmarkRow[] = [];
  const issues: MeasuredIssue[] = parsed.errors.map((error) => ({
    line: (error.row ?? 0) + 1,
    message: error.message,
  }));
  parsed.data.forEach((item, index) => {
    const normalized = normalizeRow(item);
    if (typeof normalized === "string") issues.push({ line: index + 2, message: normalized });
    else rows.push(normalized);
  });
  assertRowLimit(rows, issues);
  return { rows, issues, sourceFormat: "csv" };
}

export function compareMeasured(
  row: BenchmarkRow,
  predictedUs: number | null,
  theoryUs: number | null,
): MeasuredComparison {
  if (row.deviceUs <= 0) {
    return {
      row,
      predictedUs,
      theoryUs,
      errorRatio: null,
      attainment: null,
      audit: false,
      reason: "deviceUs ≤ 0，样本被拒绝",
    };
  }
  const errorRatio =
    predictedUs === null ? null : (predictedUs - row.deviceUs) / row.deviceUs;
  const attainment = theoryUs === null ? null : theoryUs / row.deviceUs;
  return {
    row,
    predictedUs,
    theoryUs,
    errorRatio,
    attainment,
    audit: attainment !== null && attainment > 1,
    reason: predictedUs === null ? "缺少同形状预测值" : null,
  };
}

/** Demo rows are deliberately marked; they never enter the estimator. */
export function demoBenchmarkRows(
  deviceId: string,
  items: Array<{ opId: string; shape: string; predictedUs: number }>,
): BenchmarkRow[] {
  return items.map((item, index) => {
    const drift = 1 + 0.18 * Math.sin(index * 1.7 + 0.4);
    return {
      deviceId,
      revision: "synthetic-1",
      driver: "demo",
      backend: "demo",
      opId: item.opId,
      shape: item.shape,
      dtype: "BF16",
      layout: "row-major",
      ranks: 1,
      warmup: 5,
      repeats: 20,
      statistic: "mean",
      deviceUs: item.predictedUs * drift,
      eagerUs: item.predictedUs * drift + 4.2,
      source: "demo-synthetic",
      date: new Date(0).toISOString().slice(0, 10),
    };
  });
}
