import { chmod, mkdir, rm } from "node:fs/promises";
import { dirname } from "node:path";
import { createServer, type Server } from "node:net";

import { encodeMessage } from "./protocol.js";
import { PiReviewSession } from "./session.js";
import { PROTOCOL_VERSION, type AgentFactory } from "./types.js";

export async function startServer(options: {
  socketPath: string;
  maxConcurrentRuns: number;
  agentFactory: AgentFactory;
}): Promise<Server> {
  let activeRuns = 0;
  await mkdir(dirname(options.socketPath), { recursive: true });
  await rm(options.socketPath, { force: true });
  const server = createServer((socket) => {
    if (activeRuns >= options.maxConcurrentRuns) {
      socket.end(
        encodeMessage({
          protocol: PROTOCOL_VERSION,
          type: "error",
          runId: "unassigned",
          payload: {
            code: "pi_runtime_busy",
            message: "Pi Sidecar 并发已满",
          },
        }),
      );
      return;
    }
    activeRuns += 1;
    new PiReviewSession(socket, options.agentFactory, () => {
      activeRuns = Math.max(0, activeRuns - 1);
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(options.socketPath, () => {
      server.off("error", reject);
      resolve();
    });
  });
  await chmod(options.socketPath, 0o660);
  return server;
}
