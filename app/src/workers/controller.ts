import EngineWorker from "./engine.worker?worker&inline";
import { executeJob } from "./runJob";
import type { ReplyMsg, RunRequest } from "./messages";

export class EngineController {
  private worker: Worker | null = null;
  private localCancelled = false;
  private currentRunId = "";
  private lastRequest: RunRequest | null = null;
  private readonly onReply: (reply: ReplyMsg) => void;

  constructor(onReply: (reply: ReplyMsg) => void) {
    this.onReply = onReply;
    this.spawn();
  }

  private spawn(): void {
    if (typeof Worker === "undefined" || (typeof location !== "undefined" && location.protocol === "file:")) {
      this.worker = null;
      return;
    }
    try {
      this.worker = new EngineWorker();
      this.worker.onmessage = (event: MessageEvent<ReplyMsg>) => {
        this.onReply(event.data);
      };
      this.worker.onerror = (event) => {
        this.worker?.terminate();
        this.worker = null;
        this.onReply({
          type: "error",
          runId: this.currentRunId || "unknown",
          code: "E_WORKER",
          path: "worker",
          message: event.message || "Worker 执行失败，已回退主线程重跑",
        });
        if (this.lastRequest) {
          const request = this.lastRequest;
          void executeJob(request, this.onReply, () => this.localCancelled);
        }
      };
    } catch {
      this.worker = null;
    }
  }

  run(request: RunRequest): void {
    this.lastRequest = request;
    this.currentRunId = request.runId;
    this.localCancelled = false;
    if (this.worker) {
      try {
        this.worker.postMessage(request);
      } catch (error) {
        this.onReply({
          type: "error",
          runId: request.runId,
          code: "E_WORKER_CLONE",
          path: "worker.postMessage",
          message: error instanceof Error ? error.message : String(error),
        });
      }
    } else {
      void executeJob(request, this.onReply, () => this.localCancelled);
    }
  }

  cancel(runId: string): void {
    this.localCancelled = true;
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
      this.spawn();
    }
    this.onReply({ type: "cancelled", runId });
  }

  dispose(): void {
    this.localCancelled = true;
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }
}
