/** Shared domain types. All durations are seconds, all sizes bytes, all rates per second. */

export type DType = "BF16" | "FP16" | "FP8" | "MXFP8" | "MXFP4" | "FP4" | "W4A8" | "W4A4" | "INT8";
export type Phase = "P" | "D";
export type Bound = "compute" | "hbm" | "l2" | "network" | "host" | "fixed";
export type OpClass = "gemm" | "attention" | "vector" | "comm" | "memory" | "host";
export type Status = "OK" | "INVALID" | "OOM" | "UNSUPPORTED" | "UNKNOWN" | "SLO_FAIL";

export interface Parallel {
  tp: number;
  pp: number;
  dp: number;
  pcp: number;
  dcp: number;
  ep: number;
}

export interface PrecisionConfig {
  w: DType;
  a: DType;
  q: DType;
  kv: DType;
  linear: DType;
  /** Routed MoE expert weights/activations; shared experts and router use w/a. */
  expert: DType;
}

export interface ModelPrecisionOption {
  id: string;
  label: string;
  description: string;
  precision: PrecisionConfig;
}

export interface Workload {
  prompt: number;
  output: number;
  batchPerReplica: number;
  arrivalRps: number;
}

export interface RuntimeConfig {
  blockTokens: number;
  prefixTokens: number;
  chunkTokens: number;
  firstToken: "P" | "D";
  offloadTokens: number;
  continuous: boolean;
  draftSteps: number;
  draftAcceptance: number;
  /** Include MTP/DSpark layers in decode ops and MTP KV (capacity still counts MTP weights). */
  includeMtp: boolean;
  /** DeepSeek V4.1 W8A8 sparse compressed-KV INT8 layout (1765 B/token persistent). */
  sparseKvInt8: boolean;
}

export interface SloConfig {
  ttftP99Ms: number | null;
  itlP99Ms: number | null;
  e2eP99Ms: number | null;
}

export interface PdConfig {
  mode: "mixed" | "split";
  budget: number;
  initialP: number;
  pDeviceId: string;
  dDeviceId: string;
  linkGBs: number;
  setupUs: number;
}

export interface Scene {
  schemaVersion: 1;
  modelId: string;
  devices: string[];
  topologyId: string;
  mode: "theory" | "expected";
  efficiencyId: string | null;
  precision: PrecisionConfig;
  parallel: Parallel;
  workload: Workload;
  runtime: RuntimeConfig;
  slo: SloConfig;
  pd: PdConfig;
  seed: number;
}

export interface Reason {
  code: string;
  path: string;
  detail: string;
}

export function reason(code: string, path: string, detail: string): Reason {
  return { code, path, detail };
}

export interface MlaSpec {
  kvLoraRank: number;
  qLoraRank: number;
  ropeDim: number;
}

export interface VisionSpec {
  layers: number;
  hidden: number;
  heads: number;
  intermediate: number;
  patchSize: number;
  downsampleRatio?: number;
  inChannels?: number;
  temporalPatchSize?: number;
  numPositionEmbeddings?: number;
}

export interface EngramSpec {
  layerIds: number[];
  maxNgram: number;
  numEmbeddings: number[];
  headDim: number;
  /** Hash heads per n-gram order (hash cols = (maxNgram - 1) * numHeads). */
  numHeads?: number;
}

export interface DSparkSpec {
  blockSize: number;
  targetLayerCount: number;
  markovRank: number;
  experts: number;
  topK: number;
}

export interface SparseAttentionSpec {
  indexerHeads: number;
  indexerHeadDim: number;
  topK: number;
  compressRatios: number[];
  /** Query/key head split for indexers whose projection is (qHeads + kvHeads) x headDim. */
  indexerKvHeads?: number;
  /** Compression group size for indexers whose QSA compresses tokens before scoring. */
  indexerCompressRatio?: number;
}

export interface HyperConnectionSpec {
  count: number;
  lowrank: number;
}

/** Per-layer embedding (PLE) and hashed n-gram table (Qwen4). */
export interface PleSpec {
  /** 0-based decoder layer ids carrying a PLE layer. */
  layerIds: number[];
  convKernel: number;
  keyWidth: number;
  valueWidth: number;
  /** (ngram_size - 1) x heads_per_ngram. */
  ngramHeads: number;
  ngramSize?: number;
  ngramVocabBase: number;
  ngramVocabDivisibleBy: number;
  ngramDim: number;
  /** Total n-gram rows override; derived from the prime-padded config when omitted. */
  ngramRows?: number;
  /** Keep the n-gram table in host memory instead of accelerator resident weights. */
  hostOffload?: boolean;
}

export interface WeightLedger {
  totalBytes: number;
  distributedBytes: number;
  tpShardedBytes: number;
  /** K/V projections sharded by min(tp, kvHeads); omitted for models without GQA KV sharding. */
  kvShardedBytes?: number;
  replicatedBytes: number;
  /** Checkpoint tensors kept in host memory (for example Qwen4 n-gram embedding). */
  hostBytes?: number;
}

export interface ModelSpec {
  id: string;
  name: string;
  revision: string;
  family: string;
  source: string;
  license: string;
  verified: boolean;
  support: "synthetic" | "partial" | "verified";
  numLayers: number;
  hidden: number;
  qHeads: number;
  kvHeads: number;
  headDim: number;
  /** Maximum trained context from config (`max_position_embeddings`). */
  maxContext?: number;
  /** Full-attention Q projection also emits a sigmoid output gate (Qwen3.5). */
  qGate?: boolean;
  /** RMSNorm on full-attention Q/K head dimensions (Qwen3.5/Qwen4). */
  qkNorm?: boolean;
  intermediate: number;
  vocab: number;
  tieEmbedding: boolean;
  norm: "RMSNorm" | "LayerNorm";
  activation: "SwiGLU" | "GELU";
  attention: "GQA" | "MHA" | "MQA" | "MLA";
  attentionLayerTypes?: Array<"full" | "linear">;
  linearAttention?: {
    numKeyHeads: number;
    numValueHeads: number;
    keyHeadDim: number;
    valueHeadDim: number;
    convKernel: number;
  };
  /** Gated residual hyper-connection projections (Qwen4). */
  hyperConnection?: HyperConnectionSpec;
  /** Per-layer embedding + hashed n-gram table (Qwen4). */
  ple?: PleSpec;
  ffn: "dense" | "moe";
  layerTypes: Array<"dense" | "moe">;
  experts: number;
  topK: number;
  sharedExperts: number;
  moeIntermediate: number;
  sharedIntermediate?: number;
  window: number | null;
  mla: MlaSpec | null;
  /** Optional model-specific persistent KV bytes per token, keyed by resolved KV storage dtype. */
  kvBytesPerToken?: Partial<Record<DType, number>>;
  vision?: VisionSpec;
  engram?: EngramSpec;
  sparseAttention?: SparseAttentionSpec;
  mtpLayers?: number;
  /** Exact checkpoint-derived per-card weight partition, keyed by precision option id. */
  weightLedgers?: Record<string, WeightLedger>;
  /** Exact ledgers for resolved fallback storage signatures: w|a|q|kv|linear|expert. */
  weightLedgerByStorage?: Record<string, WeightLedger>;
  /** Specialized architecture path (e.g. deepseek-v41). */
  architecture?: string;
  /** Grouped O-projection LoRA rank/groups for DeepSeek V4.1 CSA2. */
  oGroups?: number;
  oLoRA?: number;
  /** CSA2 shared KV cache source layers and indexer source layers. */
  kvSourceLayers?: number[];
  indexSourceLayers?: number[];
  candidateTopkBlocks?: number;
  candidateBlockSize?: number;
  /** Hyper-connection stream multiplier (DeepSeek V4/V4.1). */
  hcMult?: number;
  /** DSpark speculative draft head metadata (DeepSeek V4.1). */
  dspark?: DSparkSpec;
  /** Only config-declared precision schemes; never inferred combinations. */
  precisionOptions?: ModelPrecisionOption[];
  notes: string[];
}

export interface EfficiencyProfile {
  id: string;
  label: string;
  compute: number;
  vector: number;
  hbm: number;
  l2: number;
  network: number;
  host: number;
  assumed: boolean;
  source: string;
}

export interface DeviceCalibration {
  status: "datasheet" | "estimated" | "measured";
  verifiedFields: string[];
  estimatedFields: string[];
  efficiencyProfileId: string;
  efficiencyStatus: "assumed" | "measured";
  sourceUrls: string[];
  notes: string[];
}

export interface DeviceSpec {
  id: string;
  name: string;
  vendor: string;
  revision: string;
  memoryBytes: number;
  memoryLabel?: string;
  denseFlops: number;
  vectorFlops: number;
  hbmBw: number;
  /** Host/PCIe read bandwidth for KV offload / Engram lookup; defaults to 64 GB/s. */
  hostBw?: number;
  l2Bytes: number;
  l2Bw: number;
  units: number;
  tile: { m: number; n: number; k: number };
  launchS: number;
  dtypePeak: Partial<Record<DType, number>>;
  supportedDtypes: DType[];
  nativeDtypes: DType[];
  efficiency: EfficiencyProfile;
  verified: boolean;
  support: "synthetic" | "partial" | "verified";
  source: string;
  calibration?: DeviceCalibration;
}

export interface TopologySpec {
  id: string;
  name: string;
  cards: number;
  cardsPerDomain: number;
  intraBw: number;
  intraStartupS: number;
  interBw: number | null;
  interStartupS: number | null;
  verified: boolean;
  support?: "synthetic" | "partial" | "verified";
  source: string;
}

export interface OpCost {
  id: string;
  layer: number;
  rank: number;
  phase: Phase;
  kind: string;
  opClass: OpClass;
  shape: Record<string, number>;
  dtype: string;
  unit: string;
  calls: number;
  flops: number;
  hbmBytes: number;
  l2Bytes: number;
  wireBytes: number;
  computeS: number;
  hbmS: number;
  l2S: number;
  fixedS: number;
  durationS: number;
  bound: Bound;
  formulaId: string;
  inputs: Record<string, number | string>;
  assumptions: string[];
  sourceIds: string[];
}

export interface FusionSaving {
  id: string;
  sourceIds: string[];
  savedLaunchS: number;
  savedHbmBytes: number;
  savedL2Bytes: number;
  savedS: number;
  note: string;
}

export interface MemoryTensor {
  id: string;
  kind: string;
  bytes: number;
  born: number;
  lastUse: number;
  rank: number;
}

export interface MemoryBreakdown {
  totalBytes: number;
  residentBytes: number;
  capacityBytes: number;
  weightsBytes: number;
  /** Per-card weight capacity split by model module (embedding/attention/linear/moe/mtp/vision/engram/other). */
  weightModules: Record<string, number>;
  /** Checkpoint weights intentionally kept in host memory (CPU offload). */
  hostWeightBytes: number;
  kvBytes: number;
  /** KV composition: persistent compressed+index, bounded window rings, DSpark windows, Engram hash state. */
  kvPersistentBytes: number;
  kvWindowBytes: number;
  kvDraftWindowBytes: number;
  kvHashStateBytes: number;
  linearStateBytes: number;
  activeBytes: number;
  workspaceBytes: number;
  commBytes: number;
  reserveBytes: number;
  peakPhase: Phase;
  peakTimeS: number;
  tensors: MemoryTensor[];
}

export interface CandidatePlan {
  id: string;
  deviceId: string;
  topologyId: string;
  parallel: Parallel;
  batchPerReplica: number;
  replicas: number;
  usedCards: number;
}

export interface FlopsBreakdown {
  attention: number;
  moe: number;
  ffn: number;
  head: number;
  other: number;
  total: number;
}

export interface Candidate {
  id: string;
  sceneHash: string;
  deviceId: string;
  plan: CandidatePlan;
  cards: number;
  status: Status;
  peakBytes: number | null;
  systemPeakBytes: number | null;
  peakBreakdown: MemoryBreakdown | null;
  ttftS: number | null;
  serviceTtftS: number | null;
  queueWaitS: number | null;
  tpotS: number | null;
  itlS: number | null;
  e2eS: number | null;
  promptTps: number | null;
  outputTps: number | null;
  qps: number | null;
  singleUserTps: number | null;
  stageTimesS: number[];
  prefillBatchS: number | null;
  decodeBatchS: number | null;
  prefillMfu: number | null;
  prefillMbu: number | null;
  prefillMcu: number | null;
  prefillCbu: number | null;
  decodeMfu: number | null;
  decodeMbu: number | null;
  decodeMcu: number | null;
  decodeCbu: number | null;
  decodeComputeIntensity: number | null;
  decodeFlopsPerCapacity: number | null;
  decodeFlopsPerCapacityS: number | null;
  decodeBandwidthPerCapacity: number | null;
  decodeBandwidthPerCapacityS: number | null;
  decodeFlopsPerComm: number | null;
  decodeFp8EquivalentFlops: number | null;
  decodeInt8EquivalentFlops: number | null;
  decodeFlopsBreakdown: FlopsBreakdown | null;
  utilization: number | null;
  queueStable: boolean;
  bottleneck: Bound | null;
  opCosts: OpCost[];
  fusionSavings: FusionSaving[];
  reasons: Reason[];
  warnings: string[];
}

export interface RejectionSummary {
  code: string;
  count: number;
  examplePath: string;
  detail: string;
}

export interface ScanCoverage {
  considered: number;
  attempted: number;
  valid: number;
  truncated: boolean;
  grid: string;
}

export interface ScanResult {
  candidates: Candidate[];
  rejected: RejectionSummary[];
  coverage: ScanCoverage;
}

export interface PdSide {
  deviceId: string;
  topologyId: string;
  parallel: Parallel;
  batchPerReplica: number;
  world: number;
  instances: number;
  usedCards: number;
  promptTps: number | null;
  outputTps: number | null;
  qps: number | null;
  ttftS: number | null;
  itlS: number | null;
  peakBytes: number | null;
  status: Status;
}

export interface PdCandidate {
  id: string;
  pBudget: number;
  dBudget: number;
  p: PdSide;
  d: PdSide;
  qp: number | null;
  qd: number | null;
  qkv: number | null;
  q: number | null;
  bottleneck: "P" | "D" | "KV" | null;
  remainingCards: number;
  kvBytesPerRequest: number;
  status: Status;
  reasons: Reason[];
  ttftS: number | null;
  itlS: number | null;
  e2eS: number | null;
}

export interface RequestRecord {
  id: string;
  arrivalMs: number;
  inputTokens: number;
  outputTokens: number;
  prefixId: string | null;
  line: number;
  synthetic?: boolean;
}

export interface ReplayEvent {
  timeMs: number;
  type: string;
  requestId: string;
  detail: string;
}

export interface Percentiles {
  p50: number | null;
  p90: number | null;
  p99: number | null;
  count: number;
}

export interface TailRequest {
  id: string;
  arrivalMs: number;
  queueMs: number;
  ttftMs: number;
  itlMs: number | null;
  e2eMs: number;
  outputTokens: number;
  status: "done" | "timeout" | "unfinished";
}

export interface ReplayResult {
  mode: "mixed" | "split";
  requests: number;
  completed: number;
  unfinished: number;
  timedOut: number;
  rejected: number;
  ttft: Percentiles;
  itl: Percentiles;
  e2e: Percentiles;
  outputTps: number;
  outputTpsPerCard: number;
  usedCards: number;
  peakConcurrency: number;
  peakQueue: number;
  memoryFeasible: number;
  admitted: number;
  observationMs: number;
  synthetic: boolean;
  events: ReplayEvent[];
  tail: TailRequest[];
  warnings: string[];
}

export interface BenchmarkRow {
  deviceId: string;
  revision: string;
  driver: string;
  backend: string;
  opId: string;
  shape: string;
  dtype: string;
  layout: string;
  ranks: number;
  warmup: number;
  repeats: number;
  statistic: string;
  deviceUs: number;
  eagerUs: number | null;
  source: string;
  date: string;
}

export interface MeasuredComparison {
  row: BenchmarkRow;
  predictedUs: number | null;
  theoryUs: number | null;
  errorRatio: number | null;
  attainment: number | null;
  audit: boolean;
  reason: string | null;
}
