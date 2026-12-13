import { computed, ref } from "vue";
import { defineStore } from "pinia";
import type { Scene } from "../schema/types";
import { parseScene, SceneValidationError, createDefaultScene } from "../schema/scene";
import { hashObject } from "../schema/hash";
import { createRealScene, listDevices, listModels, listTopologies, EFFICIENCIES, validateSceneCatalog } from "../catalog";

const STORAGE_KEY = "llm-infer-estimator.scene.v2";

function deepFreeze<T>(value: T): T {
  if (value && typeof value === "object") {
    for (const key of Object.keys(value as object)) {
      deepFreeze((value as Record<string, unknown>)[key]);
    }
    Object.freeze(value);
  }
  return value;
}

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function loadScene(): Scene {
  try {
    if (typeof localStorage !== "undefined") {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = parseScene(JSON.parse(raw));
        if (validateSceneCatalog(parsed).length === 0) return parsed;
      }
    }
  } catch {
    // Storage may be unavailable or the stored scene may be stale; fall through.
  }
  return createRealScene();
}

export const useScenarioStore = defineStore("scenario", () => {
  const draft = ref<Scene>(clone(loadScene()));
  const snapshot = ref<Scene>(deepFreeze(clone(draft.value)));
  const sceneHash = ref(hashObject(snapshot.value));
  const revision = ref(1);
  const lastError = ref<string | null>(null);
  const storageAvailable = ref(typeof localStorage !== "undefined");
  const models = ref(listModels());
  const devices = ref(listDevices());
  const topologies = ref(listTopologies());
  const efficiencies = ref(Object.values(EFFICIENCIES));

  function refreshCatalog(): void {
    models.value = listModels();
    devices.value = listDevices();
    topologies.value = listTopologies();
    efficiencies.value = Object.values(EFFICIENCIES);
  }

  const diff = computed(() => {
    const left = JSON.stringify(snapshot.value);
    const right = JSON.stringify(draft.value);
    return left === right ? [] : [left, right];
  });

  function persist(scene: Scene): void {
    try {
      if (typeof localStorage !== "undefined") {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(scene));
        storageAvailable.value = true;
      }
    } catch {
      storageAvailable.value = false;
    }
  }

  function apply(next: Scene): boolean {
    try {
      const parsed = parseScene(next);
      const assetReasons = validateSceneCatalog(parsed);
      if (assetReasons.length > 0) {
        throw new SceneValidationError(assetReasons);
      }
      draft.value = clone(parsed);
      snapshot.value = deepFreeze(clone(parsed));
      sceneHash.value = hashObject(parsed);
      revision.value++;
      lastError.value = null;
      persist(parsed);
      return true;
    } catch (error) {
      if (error instanceof SceneValidationError) {
        lastError.value = error.reasons
          .map((reason) => `${reason.code} ${reason.path}: ${reason.detail}`)
          .join("; ");
      } else {
        lastError.value = error instanceof Error ? error.message : String(error);
      }
      return false;
    }
  }

  function reset(): void {
    apply(createRealScene());
  }

  function resetSmoke(): void {
    apply(createDefaultScene());
  }

  return {
    draft,
    snapshot,
    sceneHash,
    revision,
    lastError,
    storageAvailable,
    models,
    devices,
    topologies,
    efficiencies,
    diff,
    apply,
    refreshCatalog,
    reset,
    resetSmoke,
  };
});
