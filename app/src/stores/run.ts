import { computed, ref } from "vue";
import { defineStore } from "pinia";
import type {
  BenchmarkRow,
  Candidate,
  Parallel,
  PdCandidate,
  RejectionSummary,
  ReplayResult,
  RequestRecord,
  ScanCoverage,
} from "../schema/types";
import type { ReplayOptions, ReplayPlan } from "../replay/simulator";
import type { ReplyMsg, RunRequest } from "../workers/messages";
import { EngineController } from "../workers/controller";
import type { SensitivityRow } from "../search/sensitivity";
import type { SensitivityRequest } from "../workers/messages";
import type { ScanGrid } from "../core/engine";

export type RunStatus = "idle" | "running" | "partial" | "done" | "error" | "cancelled";

let controller: EngineController | null = null;
let sequence = 0;
let preferred: { deviceId: string; parallel: Parallel; batch: number } | null = null;
let userPicked = false;

function nextRunId(): string {
  sequence++;
  return `run-${Date.now().toString(36)}-${sequence}`;
}

function plain<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export const useRunStore = defineStore("run", () => {
  const runId = ref("");
  const status = ref<RunStatus>("idle");
  const stale = ref(false);
  const candidates = ref<Candidate[]>([]);
  const rejected = ref<RejectionSummary[]>([]);
  const coverage = ref<ScanCoverage | null>(null);
  const selectedCandidateId = ref("");
  const error = ref<{ code: string; path: string; message: string } | null>(null);
  const pdResults = ref<PdCandidate[]>([]);
  const pdConsidered = ref(0);
  const sensitivityRows = ref<SensitivityRow[]>([]);
  const replayResult = ref<ReplayResult | null>(null);
  const traceRequests = ref<RequestRecord[]>([]);
  const traceMeta = ref<string[]>([]);
  const measuredRows = ref<BenchmarkRow[]>([]);

  const selectedCandidate = computed(
    () => candidates.value.find((candidate) => candidate.id === selectedCandidateId.value) ?? null,
  );

  function mergeRows(rows: Candidate[]): void {
    const existing = new Map(candidates.value.map((candidate) => [candidate.id, candidate]));
    for (const row of rows) existing.set(row.id, row);
    candidates.value = [...existing.values()];
    if (!userPicked) {
      const matches = (candidate: Candidate) =>
        preferred !== null &&
        candidate.deviceId === preferred.deviceId &&
        candidate.plan.batchPerReplica === preferred.batch &&
        candidate.plan.parallel.tp === preferred.parallel.tp &&
        candidate.plan.parallel.pp === preferred.parallel.pp &&
        candidate.plan.parallel.dp === preferred.parallel.dp &&
        candidate.plan.parallel.pcp === preferred.parallel.pcp &&
        candidate.plan.parallel.dcp === preferred.parallel.dcp &&
        candidate.plan.parallel.ep === preferred.parallel.ep;
      const pick =
        candidates.value.find((candidate) => matches(candidate) && candidate.status !== "INVALID") ??
        candidates.value.find((candidate) => candidate.status === "OK" || candidate.status === "SLO_FAIL") ??
        candidates.value.find((candidate) => candidate.status !== "INVALID" && candidate.status !== "UNSUPPORTED");
      if (pick) selectedCandidateId.value = pick.id;
    }
  }

  function handleReply(reply: ReplyMsg): void {
    if (!reply || reply.runId !== runId.value) return;
    if (reply.type === "partial") {
      mergeRows(reply.rows);
      if (reply.sensitivity) {
        const incoming = reply.sensitivity;
        const ids = new Set(incoming.map((row) => row.id));
        sensitivityRows.value = [
          ...sensitivityRows.value.filter((row) => !ids.has(row.id)),
          ...incoming,
        ];
      }
      status.value = "partial";
      error.value = null;
      return;
    }
    if (reply.type === "done") {
      if (reply.candidates) mergeRows(reply.candidates);
      if (reply.rejected) rejected.value = reply.rejected;
      if (reply.coverage !== undefined) coverage.value = reply.coverage;
      if (reply.pd) pdResults.value = reply.pd;
      if (reply.sensitivity) sensitivityRows.value = reply.sensitivity;
      if (reply.replay !== undefined) replayResult.value = reply.replay;
      status.value = "done";
      stale.value = false;
      error.value = null;
      return;
    }
    if (reply.type === "error") {
      status.value = "error";
      error.value = { code: reply.code, path: reply.path, message: reply.message };
      return;
    }
    if (reply.type === "cancelled") {
      status.value = "cancelled";
    }
  }

  function ensureController(): EngineController {
    if (!controller) controller = new EngineController(handleReply);
    return controller;
  }

  function begin(job: RunRequest["job"], options: RunRequest["options"], scene: RunRequest["scene"]): string {
    preferred = { deviceId: scene.devices[0], parallel: scene.parallel, batch: scene.workload.batchPerReplica };
    const id = nextRunId();
    runId.value = id;
    status.value = "running";
    stale.value = false;
    error.value = null;
    if (job === "scan" || job === "single") {
      userPicked = false;
      candidates.value = [];
      rejected.value = [];
      coverage.value = null;
      selectedCandidateId.value = "";
    }
    if (job === "pd") pdResults.value = [];
    if (job === "sensitivity") sensitivityRows.value = [];
    if (job === "replay") replayResult.value = null;
    ensureController().run({ type: "run", runId: id, job, scene, options });
    return id;
  }

  function startScan(
    scene: RunRequest["scene"],
    maxCandidates = 240,
    scanGrid?: ScanGrid,
  ): string {
    return begin("scan", { maxCandidates, scanGrid }, scene);
  }

  function startSingle(
    scene: RunRequest["scene"],
    deviceId: string,
    parallel?: Parallel,
    batchPerReplica?: number,
  ): string {
    return begin("single", { deviceId, parallel: parallel ? plain(parallel) : undefined, batchPerReplica }, scene);
  }

  function startPd(
    scene: RunRequest["scene"],
    options: {
      pCandidates?: Candidate[];
      dCandidates?: Candidate[];
      budget?: number;
      step?: number;
      linkGBs?: number;
      setupUs?: number;
      arrivalRps?: number;
      firstToken?: "P" | "D";
      maxResults?: number;
      deepSearch?: boolean;
    },
  ): string {
    pdConsidered.value = 0;
    return begin(
      "pd",
      {
        ...options,
        pCandidates: options.pCandidates ? plain(options.pCandidates) : undefined,
        dCandidates: options.dCandidates ? plain(options.dCandidates) : undefined,
        maxCandidates: 80,
      },
      scene,
    );
  }

  function startSensitivity(
    scene: RunRequest["scene"],
    request: SensitivityRequest,
  ): string {
    return begin("sensitivity", { sensitivity: request }, scene);
  }

  function startReplay(
    scene: RunRequest["scene"],
    plan: ReplayPlan,
    requests: RequestRecord[],
    options: ReplayOptions = {},
  ): string {
    return begin("replay", { replayPlan: plain(plan), requests: plain(requests), replayOptions: options }, scene);
  }

  function cancel(): void {
    if (controller && runId.value) controller.cancel(runId.value);
  }

  function selectCandidate(id: string): void {
    userPicked = true;
    selectedCandidateId.value = id;
  }

  function markStale(): void {
    if (status.value !== "idle") stale.value = true;
  }

  function setTraceRequests(requests: RequestRecord[], meta: string[] = []): void {
    traceRequests.value = requests;
    traceMeta.value = meta;
    // A new request set invalidates any replay produced from the previous one.
    replayResult.value = null;
  }

  function setMeasuredRows(rows: BenchmarkRow[]): void {
    measuredRows.value = rows;
  }

  function setPdConsidered(value: number): void {
    pdConsidered.value = value;
  }

  function clearReplay(): void {
    replayResult.value = null;
  }

  return {
    runId,
    status,
    stale,
    candidates,
    rejected,
    coverage,
    selectedCandidateId,
    selectedCandidate,
    error,
    pdResults,
    pdConsidered,
    sensitivityRows,
    replayResult,
    traceRequests,
    traceMeta,
    measuredRows,
    startScan,
    startSingle,
    startPd,
    startSensitivity,
    startReplay,
    cancel,
    selectCandidate,
    markStale,
    setTraceRequests,
    setMeasuredRows,
    setPdConsidered,
    clearReplay,
  };
});
