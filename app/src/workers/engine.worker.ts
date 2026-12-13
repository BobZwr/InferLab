import { executeJob } from "./runJob";
import type { RequestMsg } from "./messages";

const ctx = self as unknown as {
  postMessage: (message: unknown) => void;
  onmessage: ((event: MessageEvent<RequestMsg>) => void) | null;
};

let cancelled = false;
let currentRunId = "";
let activeToken = 0;

ctx.onmessage = (event: MessageEvent<RequestMsg>) => {
  const message = event.data;
  if (message.type === "cancel") {
    if (message.runId === currentRunId) cancelled = true;
    return;
  }
  // Starting a new run invalidates the previous one even if its generator has
  // not reached a cancellation check yet.
  const token = ++activeToken;
  currentRunId = message.runId;
  cancelled = false;
  void executeJob(
    message,
    (reply) => ctx.postMessage(reply),
    () => cancelled || token !== activeToken,
  );
};
