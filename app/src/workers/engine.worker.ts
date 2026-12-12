import { executeJob } from "./runJob";
import type { RequestMsg } from "./messages";

const ctx = self as unknown as {
  postMessage: (message: unknown) => void;
  onmessage: ((event: MessageEvent<RequestMsg>) => void) | null;
};

let cancelled = false;
let currentRunId = "";

ctx.onmessage = (event: MessageEvent<RequestMsg>) => {
  const message = event.data;
  if (message.type === "cancel") {
    if (message.runId === currentRunId) cancelled = true;
    return;
  }
  currentRunId = message.runId;
  cancelled = false;
  void executeJob(
    message,
    (reply) => ctx.postMessage(reply),
    () => cancelled,
  );
};
