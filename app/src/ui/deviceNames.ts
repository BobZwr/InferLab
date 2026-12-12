const SHORT_NAMES: Record<string, string> = {
  "nvidia-h100-sxm-80gb": "H100 SXM",
  "nvidia-h200-sxm-141gb": "H200 SXM",
  "nvidia-b200-sxm-192gb": "B200 SXM",
  "nvidia-a100-sxm-80gb": "A100 SXM",
  "nvidia-l40s-48gb": "L40S",
  "nvidia-rtx-4090-24gb": "RTX 4090",
  "nvidia-h20-96gb": "H20",
};

export function shortDeviceName(id: string): string {
  if (SHORT_NAMES[id]) return SHORT_NAMES[id];
  return id;
}
