import { computed, ref } from "vue";
import { defineStore } from "pinia";

export type PageKey =
  | "overview"
  | "structure"
  | "operators"
  | "parallel"
  | "pd"
  | "bench"
  | "trace"
  | "sensitivity"
  | "endtoend"
  | "assets";

export const useUiStore = defineStore("ui", () => {
  const page = ref<PageKey>("overview");
  const visibleDevices = ref<string[]>([]);
  const sloOnly = ref(false);
  const phase = ref<"P" | "D">("P");
  const selectedLayer = ref(0);
  const selectedOpId = ref("");
  const selectedRank = ref(0);
  const axis = ref<"PP" | "DP" | "TP" | "EP" | "DCP">("TP");
  const configOpen = ref(false);
  const theme = ref<"light" | "dark">("light");
  const toastText = ref("");
  const toastId = ref(0);
  let timer: ReturnType<typeof setTimeout> | null = null;

  const visibleDeviceSet = computed(() => new Set(visibleDevices.value));

  function initDevices(devices: string[]): void {
    const valid = visibleDevices.value.filter((device) => devices.includes(device));
    visibleDevices.value = valid.length > 0 ? valid : [...devices];
  }

  function toggleDevice(device: string): boolean {
    if (visibleDevices.value.includes(device)) {
      if (visibleDevices.value.length === 1) {
        toast("至少保留一款设备");
        return false;
      }
      visibleDevices.value = visibleDevices.value.filter((item) => item !== device);
    } else {
      visibleDevices.value = [...visibleDevices.value, device];
    }
    return true;
  }

  function setPage(next: PageKey): void {
    page.value = next;
  }

  function toast(text: string): void {
    toastText.value = text;
    toastId.value++;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      toastText.value = "";
    }, 2600);
  }

  function toggleTheme(): void {
    theme.value = theme.value === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = theme.value;
  }

  return {
    page,
    visibleDevices,
    visibleDeviceSet,
    sloOnly,
    phase,
    selectedLayer,
    selectedOpId,
    selectedRank,
    axis,
    configOpen,
    theme,
    toastText,
    toastId,
    initDevices,
    toggleDevice,
    setPage,
    toast,
    toggleTheme,
  };
});
