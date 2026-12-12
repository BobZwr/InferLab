export const DEVICE_COLORS = ["#365ee9", "#06a390", "#965ed9", "#f0a044", "#cd5a87"];

export function deviceColor(deviceId: string, devices: string[]): string {
  const index = Math.max(0, devices.indexOf(deviceId));
  return DEVICE_COLORS[index % DEVICE_COLORS.length];
}

export function fmtNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e12) return `${(value / 1e12).toFixed(digits)}T`;
  if (abs >= 1e9) return `${(value / 1e9).toFixed(digits)}G`;
  if (abs >= 1e6) return `${(value / 1e6).toFixed(digits)}M`;
  if (abs >= 1e3) return `${(value / 1e3).toFixed(digits)}k`;
  if (abs >= 100) return value.toFixed(0);
  return value.toFixed(digits);
}

export function fmtMs(seconds: number | null | undefined, digits = 1): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  return `${(seconds * 1000).toFixed(digits)} ms`;
}

export function fmtUs(seconds: number | null | undefined, digits = 1): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  return `${(seconds * 1e6).toFixed(digits)} µs`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return "—";
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)} MiB`;
  if (bytes >= 2 ** 10) return `${(bytes / 2 ** 10).toFixed(1)} KiB`;
  return `${bytes.toFixed(0)} B`;
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtTps(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function statusLabel(status: string): string {
  switch (status) {
    case "OK":
      return "可行";
    case "SLO_FAIL":
      return "SLO 未达";
    case "OOM":
      return "OOM";
    case "INVALID":
      return "非法";
    case "UNSUPPORTED":
      return "不支持";
    case "UNKNOWN":
      return "未知";
    default:
      return status;
  }
}

export function statusClass(status: string): string {
  if (status === "OK") return "ok";
  if (status === "SLO_FAIL") return "warn";
  if (status === "OOM") return "bad";
  return "muted";
}

export function formatShape(shape: Record<string, number>): string {
  return Object.entries(shape)
    .filter(([, value]) => Number.isFinite(value) && value !== 0)
    .map(([key, value]) => `${key}=${value}`)
    .join(" ");
}

export function deviceMemoryLabel(device: { memoryBytes: number; memoryLabel?: string }): string {
  return device.memoryLabel ?? `${(device.memoryBytes / 2 ** 30).toFixed(0)} GiB`;
}
