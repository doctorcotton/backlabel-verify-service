import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createConnection } from "node:net";

import { afterEach, describe, expect, it } from "vitest";

import { startServer } from "./server.js";
import {
  PROTOCOL_VERSION,
  type AgentFactory,
  type JsonValue,
  type ProtocolMessage,
} from "./types.js";

interface FakeTool {
  name: string;
  execute(
    callId: string,
    args: Record<string, JsonValue>,
    signal?: AbortSignal,
  ): Promise<{ details: Record<string, JsonValue> }>;
}

const temporaryDirectories: string[] = [];

afterEach(async () => {
  await Promise.all(
    temporaryDirectories.splice(0).map((path) =>
      rm(path, { recursive: true, force: true }),
    ),
  );
});

describe("Pi Sidecar Session", () => {
  it("按顺序转发认证工具并以 submit 结果结束", async () => {
    const directory = await mkdtemp(join(tmpdir(), "backlabel-pi-test-"));
    temporaryDirectories.push(directory);
    const socketPath = join(directory, "agent.sock");
    const agentFactory: AgentFactory = ({
      tools,
      beforeToolCall,
      afterToolCall,
    }) => {
      const listeners = new Set<(event: unknown) => void | Promise<void>>();
      let aborted = false;
      return {
        subscribe(listener) {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
        async prompt() {
          for (const listener of listeners) {
            await listener({ type: "turn_start" });
          }
          for (const tool of tools as FakeTool[]) {
            const callId = `call-${tool.name}`;
            const event = { toolCall: { id: callId, name: tool.name } };
            const guard = await beforeToolCall(event);
            if (guard.block) {
              throw new Error(guard.reason);
            }
            const result = await tool.execute(
              callId,
              tool.name.startsWith("review.submit@")
                ? { decisionIds: ["decision-1"], abstain: false }
                : { chunkId: "chunk-1" },
            );
            await afterToolCall({ ...event, result });
          }
          for (const listener of listeners) {
            await listener({ type: "turn_end" });
          }
          if (aborted) {
            throw new Error("aborted");
          }
        },
        abort() {
          aborted = true;
        },
      };
    };
    const server = await startServer({
      socketPath,
      maxConcurrentRuns: 1,
      agentFactory,
    });
    const messages = await runClient(socketPath);
    await new Promise<void>((resolve) => server.close(() => resolve()));

    expect(messages.some((item) => item.type === "ready")).toBe(true);
    expect(
      messages
        .filter((item) => item.type === "tool_call")
        .filter(
          (item) => item.payload.capability !== "runtime.provider_lease",
        )
        .map((item) => item.payload.capability),
    ).toEqual(["blocks.inspect", "review.submit"]);
    const finish = messages.find((item) => item.type === "finish");
    expect(finish?.payload.status).toBe("submitted");
    expect(finish?.payload.selection).toMatchObject({
      decisionIds: ["decision-1"],
      abstain: false,
    });
  });

  it("turn 预算耗尽时保留证据并以 abstained 结束", async () => {
    const directory = await mkdtemp(join(tmpdir(), "backlabel-pi-budget-"));
    temporaryDirectories.push(directory);
    const socketPath = join(directory, "agent.sock");
    const agentFactory: AgentFactory = () => {
      const listeners = new Set<(event: unknown) => void | Promise<void>>();
      let aborted = false;
      return {
        subscribe(listener) {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
        async prompt() {
          for (const listener of listeners) {
            await listener({ type: "turn_start" });
            await listener({ type: "turn_end" });
            await listener({ type: "turn_start" });
          }
          if (aborted) {
            throw new Error("aborted");
          }
        },
        abort() {
          aborted = true;
        },
      };
    };
    const server = await startServer({
      socketPath,
      maxConcurrentRuns: 1,
      agentFactory,
    });
    const messages = await runClient(socketPath, { maxTurns: 1 });
    await new Promise<void>((resolve) => server.close(() => resolve()));

    const finish = messages.find((item) => item.type === "finish");
    expect(finish?.payload.status).toBe("abstained");
    expect(finish?.payload.budgetExhausted).toBe("maxTurns");
  });
});

async function runClient(
  socketPath: string,
  budgetOverrides: Partial<{
    maxTurns: number;
    maxToolCalls: number;
    maxProviderToolCalls: number;
    timeoutMs: number;
  }> = {},
): Promise<ProtocolMessage[]> {
  const socket = createConnection(socketPath);
  socket.setEncoding("utf8");
  const messages: ProtocolMessage[] = [];
  let buffer = "";
  const complete = new Promise<ProtocolMessage[]>((resolve, reject) => {
    socket.on("error", reject);
    socket.on("data", (chunk: string) => {
      buffer += chunk;
      let newline = buffer.indexOf("\n");
      while (newline >= 0) {
        const message = JSON.parse(
          buffer.slice(0, newline),
        ) as ProtocolMessage;
        buffer = buffer.slice(newline + 1);
        messages.push(message);
        if (message.type === "tool_call") {
          const isSubmit =
            message.payload.capability === "review.submit";
          socket.write(
            `${JSON.stringify({
              protocol: PROTOCOL_VERSION,
              type: "tool_result",
              runId: message.runId,
              payload: {
                toolCallId: message.payload.toolCallId,
                ok: true,
                result: isSubmit
                  ? {
                      decisionIds: ["decision-1"],
                      evidenceIds: ["evidence-1"],
                      abstain: false,
                    }
                  : { artifactId: "evidence-1" },
              },
            })}\n`,
          );
        }
        if (message.type === "finish" || message.type === "error") {
          resolve(messages);
        }
        newline = buffer.indexOf("\n");
      }
    });
  });
  socket.write(
    `${JSON.stringify({
      protocol: PROTOCOL_VERSION,
      type: "start",
      runId: "run-1",
      payload: {
        taskId: "task-1",
        traceId: "trace-1",
        fieldKeys: ["ingredients"],
        image: {
          mimeType: "image/png",
          base64: "iVBORw0KGgo=",
          width: 10,
          height: 10,
        },
        model: {
          id: "fake",
          api: "openai-responses",
          baseUrl: "https://gateway.example/v1",
        },
        tools: [
          {
            capability: "blocks.inspect",
            implementationId: "python-pillow",
            implementationVersion: "1.0.0",
            providerBacked: false,
            description: "查看切块",
            inputSchema: { type: "object", properties: {} },
          },
          {
            capability: "review.submit",
            implementationId: "python-validator",
            implementationVersion: "1.0.0",
            providerBacked: false,
            description: "提交证据",
            inputSchema: { type: "object", properties: {} },
          },
        ],
        budgets: {
          maxTurns: 8,
          maxToolCalls: 20,
          maxProviderToolCalls: 8,
          timeoutMs: 5_000,
          ...budgetOverrides,
        },
        manifestDigest: "manifest-digest",
      },
    })}\n`,
  );
  return complete;
}
