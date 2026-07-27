import { createPiAgent } from "./pi-agent-factory.js";
import { startServer } from "./server.js";

const socketPath =
  process.env.BACKLABEL_PI_SOCKET_PATH?.trim() ||
  "/var/run/backlabel-pi/agent.sock";
const rawConcurrency =
  process.env.BACKLABEL_PI_MAX_CONCURRENT_RUNS?.trim() || "2";
const maxConcurrentRuns = Number.parseInt(rawConcurrency, 10);
if (!Number.isInteger(maxConcurrentRuns) || maxConcurrentRuns <= 0) {
  throw new Error("BACKLABEL_PI_MAX_CONCURRENT_RUNS 必须为正整数");
}

const server = await startServer({
  socketPath,
  maxConcurrentRuns,
  agentFactory: createPiAgent,
});

const shutdown = () => {
  server.close(() => process.exit(0));
};
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
