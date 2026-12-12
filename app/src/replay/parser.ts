import Papa from "papaparse";
import type { RequestRecord } from "../schema/types";
import { ErrorCodes, EstimatorError } from "../schema/errors";

export interface ParseIssue {
  line: number;
  message: string;
}

export interface ParseResult {
  requests: RequestRecord[];
  format: "json" | "jsonl" | "csv" | "agentx";
  issues: ParseIssue[];
  warnings: string[];
  synthetic: boolean;
}

export interface ParseOptions {
  isolateBadRows?: boolean;
  maxRows?: number;
  format?: "auto" | "json" | "jsonl" | "csv" | "agentx";
}

function asNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value.trim());
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function asString(value: unknown): string | null {
  return typeof value === "string" && value.trim() !== "" ? value.trim() : null;
}

function normalizeRow(
  raw: Record<string, unknown>,
  line: number,
  index: number,
): { request: RequestRecord | null; issue: ParseIssue | null } {
  const arrivalMs = asNumber(
    raw.arrivalMs ?? raw.arrival ?? raw.arrivalTime ?? raw.arrival_time ?? raw.timestamp,
  );
  const inputTokens = asNumber(
    raw.inputTokens ?? raw.promptTokens ?? raw.input_tokens ?? raw.input_len ?? raw.input,
  );
  const outputTokens = asNumber(
    raw.outputTokens ?? raw.completionTokens ?? raw.output_tokens ?? raw.output_len ?? raw.output,
  );
  if (arrivalMs === null || arrivalMs < 0 || arrivalMs > 1e12) {
    return { request: null, issue: { line, message: `arrivalMs 非法: ${String(raw.arrivalMs)}` } };
  }
  if (
    inputTokens === null ||
    !Number.isInteger(inputTokens) ||
    inputTokens <= 0 ||
    inputTokens > 1048576
  ) {
    return { request: null, issue: { line, message: `inputTokens 非法: ${String(raw.inputTokens)}` } };
  }
  if (
    outputTokens === null ||
    !Number.isInteger(outputTokens) ||
    outputTokens <= 0 ||
    outputTokens > 1048576
  ) {
    return { request: null, issue: { line, message: `outputTokens 非法: ${String(raw.outputTokens)}` } };
  }
  const id = asString(raw.id) ?? asString(raw.requestId) ?? `r${index + 1}`;
  return {
    request: {
      id,
      arrivalMs,
      inputTokens,
      outputTokens,
      prefixId: asString(raw.prefixId),
      line,
    },
    issue: null,
  };
}

function parseJson(text: string, options: ParseOptions): ParseResult {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (error) {
    throw new EstimatorError(ErrorCodes.traceParse, "trace.json", `JSON 解析失败: ${String(error)}`);
  }
  if (!Array.isArray(data)) {
    throw new EstimatorError(ErrorCodes.traceParse, "trace.json", "JSON 顶层必须是数组");
  }
  const issues: ParseIssue[] = [];
  const requests: RequestRecord[] = [];
  data.forEach((row, index) => {
    if (typeof row !== "object" || row === null) {
      issues.push({ line: index + 1, message: "行不是对象" });
      return;
    }
    const { request, issue } = normalizeRow(row as Record<string, unknown>, index + 1, index);
    if (request) requests.push(request);
    if (issue) issues.push(issue);
  });
  return finalize(requests, issues, "json", options);
}

function parseJsonl(text: string, options: ParseOptions): ParseResult {
  const lines = text.split(/\r?\n/);
  const issues: ParseIssue[] = [];
  const requests: RequestRecord[] = [];
  lines.forEach((lineText, index) => {
    if (!lineText.trim()) return;
    let row: unknown;
    try {
      row = JSON.parse(lineText);
    } catch {
      issues.push({ line: index + 1, message: "JSONL 行解析失败" });
      return;
    }
    if (typeof row !== "object" || row === null) {
      issues.push({ line: index + 1, message: "行不是对象" });
      return;
    }
    const { request, issue } = normalizeRow(row as Record<string, unknown>, index + 1, index);
    if (request) requests.push(request);
    if (issue) issues.push(issue);
  });
  return finalize(requests, issues, "jsonl", options);
}

function parseCsv(text: string, options: ParseOptions): ParseResult {
  const parsed = Papa.parse<Record<string, unknown>>(text, {
    header: true,
    skipEmptyLines: true,
    transformHeader: (header) => header.replace(/^\uFEFF/, "").trim(),
  });
  const issues: ParseIssue[] = parsed.errors.map((error) => ({
    line: (error.row ?? 0) + 1,
    message: error.message,
  }));
  const requests: RequestRecord[] = [];
  parsed.data.forEach((row, index) => {
    const { request, issue } = normalizeRow(row, index + 2, index);
    if (request) requests.push(request);
    if (issue) issues.push(issue);
  });
  return finalize(requests, issues, "csv", options);
}

function finalize(
  requests: RequestRecord[],
  issues: ParseIssue[],
  format: ParseResult["format"],
  options: ParseOptions,
): ParseResult {
  const maxRows = options.maxRows ?? 10000;
  if (requests.length + issues.length > maxRows) {
    throw new EstimatorError(
      ErrorCodes.traceParse,
      "trace.rows",
      `行数 ${requests.length + issues.length} 超过上限 ${maxRows}`,
    );
  }
  if (requests.length === 0) {
    throw new EstimatorError(ErrorCodes.traceEmpty, "trace", "没有有效请求行");
  }
  if (issues.length > 0 && options.isolateBadRows === false) {
    throw new EstimatorError(
      ErrorCodes.traceInvalidRow,
      `trace.line[${issues[0].line}]`,
      `${issues.length} 行非法；已中止导入。首行：${issues[0].message}`,
    );
  }
  const sorted = [...requests].sort(
    (a, b) => a.arrivalMs - b.arrivalMs || a.line - b.line,
  );
  const warnings: string[] = [];
  if (issues.length > 0) warnings.push(`已隔离 ${issues.length} 行非法请求。`);
  const synthetic = false;
  return { requests: sorted, format, issues, warnings, synthetic };
}

function parseAgentX(text: string, options: ParseOptions): ParseResult {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (error) {
    throw new EstimatorError(ErrorCodes.traceParse, "trace.agentx", `AgentX JSON 解析失败: ${String(error)}`);
  }
  const root = data as Record<string, unknown>;
  const rows = Array.isArray(data)
    ? data
    : Array.isArray(root.requests)
      ? root.requests
      : Array.isArray(root.traces)
        ? root.traces
        : Array.isArray(root.data)
          ? root.data
          : null;
  if (!rows) {
    throw new EstimatorError(
      ErrorCodes.traceParse,
      "trace.agentx",
      "AgentX 需要 requests/traces/data 数组，或顶层数组",
    );
  }
  const issues: ParseIssue[] = [];
  const requests: RequestRecord[] = [];
  rows.forEach((row, index) => {
    if (Array.isArray(row)) {
      const arrivalMs = asNumber(row[0]);
      const inputTokens = asNumber(row[1]);
      const outputTokens = asNumber(row[2]);
      if (arrivalMs === null || inputTokens === null || outputTokens === null) {
        issues.push({ line: index + 1, message: "紧凑数组需要 [arrivalMs, inputTokens, outputTokens]" });
        return;
      }
      requests.push({
        id: asString(row[3]) ?? `r${index + 1}`,
        arrivalMs,
        inputTokens,
        outputTokens,
        prefixId: asString(row[4]),
        line: index + 1,
      });
      return;
    }
    if (typeof row !== "object" || row === null) {
      issues.push({ line: index + 1, message: "AgentX 行不是对象或数组" });
      return;
    }
    const { request, issue } = normalizeRow(row as Record<string, unknown>, index + 1, index);
    if (request) requests.push(request);
    if (issue) issues.push(issue);
  });
  return finalize(requests, issues, "agentx", options);
}

function isAgentXObject(text: string): boolean {
  if (!text.startsWith("{")) return false;
  try {
    const value = JSON.parse(text) as Record<string, unknown>;
    return (
      Array.isArray(value.requests) ||
      Array.isArray(value.traces) ||
      Array.isArray(value.data)
    );
  } catch {
    return false;
  }
}

function isAgentXCompactArray(text: string): boolean {
  if (!text.startsWith("[")) return false;
  try {
    const value = JSON.parse(text) as unknown;
    return Array.isArray(value) && value.length > 0 && Array.isArray(value[0]);
  } catch {
    return false;
  }
}

export function parseRequests(text: string, options: ParseOptions = {}): ParseResult {
  const clean = text.replace(/^\uFEFF/, "").trim();
  if (!clean) throw new EstimatorError(ErrorCodes.traceEmpty, "trace", "文件为空");
  const format = options.format ?? "auto";
  if (
    format === "agentx" ||
    (format === "auto" && (isAgentXObject(clean) || isAgentXCompactArray(clean)))
  ) {
    return parseAgentX(clean, options);
  }
  if (format === "json" || (format === "auto" && clean.startsWith("["))) {
    return parseJson(clean, options);
  }
  if (format === "jsonl" || (format === "auto" && clean.startsWith("{"))) {
    return parseJsonl(clean, options);
  }
  return parseCsv(clean, options);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SyntheticOptions {
  count?: number;
  arrivalRps?: number;
  prompt?: number;
  output?: number;
  seed?: number;
  pattern?: "steady" | "burst";
}

export function syntheticRequests(options: SyntheticOptions = {}): ParseResult {
  const count = options.count ?? 120;
  const arrivalRps = Math.max(0.01, options.arrivalRps ?? 2);
  const prompt = options.prompt ?? 2048;
  const output = options.output ?? 128;
  const seed = options.seed ?? 42;
  const pattern = options.pattern ?? "steady";
  const random = mulberry32(seed);
  const requests: RequestRecord[] = [];
  let time = 0;
  for (let i = 0; i < count; i++) {
    const u = Math.max(1e-9, 1 - random());
    const gapMs = (-Math.log(u) / arrivalRps) * 1000;
    const burst = pattern === "burst" && i % 20 === 0 ? 8 : 1;
    time += gapMs * burst;
    requests.push({
      id: `s${i + 1}`,
      arrivalMs: Math.round(time * 1000) / 1000,
      inputTokens: Math.max(1, Math.round(prompt * (0.7 + 0.6 * random()))),
      outputTokens: Math.max(1, Math.round(output * (0.7 + 0.6 * random()))),
      prefixId: null,
      line: i + 1,
      synthetic: true,
    });
  }
  return {
    requests,
    format: "json",
    issues: [],
    warnings: [
      `合成流量：${pattern}，arrivalRps=${arrivalRps}，seed=${seed}；不能冒充原始 trace。`,
    ],
    synthetic: true,
  };
}
