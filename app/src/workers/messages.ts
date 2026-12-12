import type {
  Candidate,
  Parallel,
  PdCandidate,
  RejectionSummary,
  ReplayResult,
  RequestRecord,
  Scene,
  ScanCoverage,
} from "../schema/types";
import type { ReplayOptions, ReplayPlan } from "../replay/simulator";
import type { SensitivityRow } from "../search/sensitivity";
import type { ScanGrid } from "../core/engine";

export type JobKind = "single" | "scan" | "pd" | "replay" | "sensitivity";

export interface SensitivityRequest {
  kind: "hardware" | "sequence" | "ep" | "batch" | "precision";
  deviceId: string;
  multipliers?: number[];
  lengths?: number[];
  eps?: number[];
  batches?: number[];
}

export interface RunOptions {
  deviceId?: string;
  parallel?: Parallel;
  batchPerReplica?: number;
  maxCandidates?: number;
  scanGrid?: ScanGrid;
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
  requests?: RequestRecord[];
  replayPlan?: ReplayPlan;
  replayOptions?: ReplayOptions;
  sensitivity?: SensitivityRequest;
}

export interface RunRequest {
  type: "run";
  runId: string;
  job: JobKind;
  scene: Scene;
  options: RunOptions;
}

export interface CancelRequest {
  type: "cancel";
  runId: string;
}

export type RequestMsg = RunRequest | CancelRequest;

export interface PartialReply {
  type: "partial";
  runId: string;
  batchId: number;
  done: number;
  total: number | null;
  rows: Candidate[];
  sensitivity?: SensitivityRow[];
}

export interface DoneReply {
  type: "done";
  runId: string;
  candidates?: Candidate[];
  rejected?: RejectionSummary[];
  coverage?: ScanCoverage | null;
  pd?: PdCandidate[];
  sensitivity?: SensitivityRow[];
  replay?: ReplayResult | null;
}

export interface ErrorReply {
  type: "error";
  runId: string;
  code: string;
  path: string;
  message: string;
}

export interface CancelledReply {
  type: "cancelled";
  runId: string;
}

export type ReplyMsg = PartialReply | DoneReply | ErrorReply | CancelledReply;
