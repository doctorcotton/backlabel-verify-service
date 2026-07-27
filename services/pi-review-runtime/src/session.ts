import type { Socket } from "node:net";

import { HostToolRelay } from "./host-tool-relay.js";
import {
  decodeMessage,
  encodeMessage,
  parseStartPayload,
} from "./protocol.js";
import {
  PROTOCOL_VERSION,
  type AgentFactory,
  type AgentLike,
  type JsonValue,
  type ProtocolMessage,
  type StartPayload,
} from "./types.js";

export class PiReviewSession {
  private buffer = "";
  private runId: string | undefined;
  private relay: HostToolRelay | undefined;
  private agent: AgentLike | undefined;
  private timeout: NodeJS.Timeout | undefined;
  private turnCount = 0;
  private toolCallCount = 0;
  private providerToolCallCount = 0;
  private finalSelection: Record<string, JsonValue> | undefined;
  private budgetReason: string | undefined;
  private finished = false;

  constructor(
    private readonly socket: Socket,
    private readonly agentFactory: AgentFactory,
    private readonly releaseRun: () => void,
  ) {
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => this.onData(chunk));
    socket.on("close", () => this.cancel("连接断开"));
    socket.on("error", (error) => this.cancel(`连接错误: ${error.message}`));
  }

  private onData(chunk: string): void {
    this.buffer += chunk;
    if (Buffer.byteLength(this.buffer) > 16 * 1024 * 1024) {
      this.fail("protocol_frame_too_large", "协议缓冲超过 16 MiB");
      return;
    }
    let newline = this.buffer.indexOf("\n");
    while (newline >= 0) {
      const line = this.buffer.slice(0, newline);
      this.buffer = this.buffer.slice(newline + 1);
      if (line.trim()) {
        try {
          this.accept(decodeMessage(line));
        } catch (error) {
          this.fail(
            "protocol_invalid",
            error instanceof Error ? error.message : String(error),
          );
        }
      }
      newline = this.buffer.indexOf("\n");
    }
  }

  private accept(message: ProtocolMessage): void {
    if (this.runId && message.runId !== this.runId) {
      throw new Error("同一连接禁止切换 runId");
    }
    if (message.type === "start") {
      if (this.runId) {
        throw new Error("同一连接只能发送一次 start");
      }
      this.runId = message.runId;
      void this.start(parseStartPayload(message.payload));
      return;
    }
    if (!this.runId) {
      throw new Error("必须先发送 start");
    }
    if (message.type === "tool_result") {
      this.relay?.acceptResult(message);
      return;
    }
    if (message.type === "cancel") {
      this.cancel("Python Host 请求取消");
      return;
    }
    throw new Error(`不支持的 Python 消息类型: ${message.type}`);
  }

  private async start(start: StartPayload): Promise<void> {
    this.relay = new HostToolRelay(this.socket, this.runId!);
    const tools = start.tools.map((item) => this.relay!.createTool(item));
    const providerBackedNames = new Set(
      start.tools
        .filter((item) => item.providerBacked)
        .map(
          (item) => `${item.capability}@${item.implementationId}`,
        ),
    );
    this.agent = this.agentFactory({
      start,
      tools,
      beforeToolCall: async (event) => {
        const toolName = readToolName(event);
        this.toolCallCount += 1;
        if (providerBackedNames.has(toolName)) {
          this.providerToolCallCount += 1;
        }
        if (this.toolCallCount > start.budgets.maxToolCalls) {
          this.exhaustBudget("maxToolCalls");
          return { block: true, reason: "max_tool_calls_exhausted" };
        }
        if (
          this.providerToolCallCount > start.budgets.maxProviderToolCalls
        ) {
          this.exhaustBudget("maxProviderToolCalls");
          return { block: true, reason: "max_provider_tool_calls_exhausted" };
        }
        this.emitEvent("tool_before", {
          toolName,
          toolCallCount: this.toolCallCount,
          providerToolCallCount: this.providerToolCallCount,
        });
        return { block: false };
      },
      afterToolCall: async (event) => {
        const toolName = readToolName(event);
        const result = readToolResult(event);
        if (toolName.startsWith("review.submit@") && result) {
          this.finalSelection = result;
        }
        this.emitEvent("tool_after", { toolName });
        return undefined;
      },
    });
    this.agent.subscribe(async (event) => {
      const eventType = readEventType(event);
      if (eventType === "turn_start") {
        this.turnCount += 1;
        if (this.turnCount > start.budgets.maxTurns) {
          this.exhaustBudget("maxTurns");
          return;
        }
        await this.relay?.updateModelTurnLease(
          String(this.turnCount),
          "acquire",
        );
        this.emitEvent("model_turn_lease_acquired", {
          turn: this.turnCount,
        });
      }
      if (eventType === "turn_end") {
        await this.relay?.updateModelTurnLease(
          String(this.turnCount),
          "release",
        );
        this.emitEvent("model_turn_lease_released", {
          turn: this.turnCount,
        });
      }
      if (
        eventType === "agent_start" ||
        eventType === "turn_start" ||
        eventType === "turn_end" ||
        eventType === "agent_end" ||
        eventType === "tool_execution_start" ||
        eventType === "tool_execution_end"
      ) {
        this.emitEvent(
          eventType,
          eventType === "agent_end"
            ? { tokenUsage: readTokenUsage(event) }
            : {},
        );
      }
    });
    this.timeout = setTimeout(() => {
      this.exhaustBudget("timeout");
    }, start.budgets.timeoutMs);
    this.write({
      protocol: PROTOCOL_VERSION,
      type: "ready",
      runId: this.runId!,
      payload: {
        manifestDigest: start.manifestDigest,
        toolCount: tools.length,
      },
    });
    try {
      await this.agent.prompt(
        `字段键：${start.fieldKeys.join("、") || "未提供"}。请开始证据编排。`,
        [
          {
            type: "image",
            data: start.image.base64,
            mimeType: start.image.mimeType,
          },
        ],
      );
      if (!this.finished) {
        this.finishWithEvidence();
      }
    } catch (error) {
      if (!this.finished) {
        if (this.budgetReason) {
          this.finishWithEvidence();
        } else {
          this.fail(
            "agent_run_failed",
            error instanceof Error ? error.message : String(error),
          );
        }
      }
    }
  }

  private exhaustBudget(reason: string): void {
    if (this.budgetReason) {
      return;
    }
    this.budgetReason = reason;
    this.emitEvent("budget_exhausted", { budget: reason });
    this.agent?.abort();
    this.relay?.abortAll(`预算耗尽: ${reason}`);
  }

  private finishWithEvidence(): void {
    this.write({
      protocol: PROTOCOL_VERSION,
      type: "finish",
      runId: this.runId!,
      payload: {
        status: this.finalSelection ? "submitted" : "abstained",
        selection: this.finalSelection ?? {},
        budgetExhausted: this.budgetReason ?? null,
        usage: {
          turns: this.turnCount,
          toolCalls: this.toolCallCount,
          providerToolCalls: this.providerToolCallCount,
        },
      },
    });
    this.finish();
  }

  private cancel(reason: string): void {
    if (this.finished) {
      return;
    }
    this.agent?.abort();
    this.relay?.abortAll(reason);
    this.fail("agent_cancelled", reason);
  }

  private fail(code: string, message: string): void {
    if (this.finished) {
      return;
    }
    if (this.runId && !this.socket.destroyed) {
      this.write({
        protocol: PROTOCOL_VERSION,
        type: "error",
        runId: this.runId,
        payload: { code, message },
      });
    }
    this.finish();
  }

  private finish(): void {
    if (this.finished) {
      return;
    }
    this.finished = true;
    if (this.timeout) {
      clearTimeout(this.timeout);
    }
    this.relay?.abortAll("运行已结束");
    this.releaseRun();
    this.socket.end();
  }

  private emitEvent(name: string, details: Record<string, JsonValue>): void {
    if (!this.runId || this.finished) {
      return;
    }
    this.write({
      protocol: PROTOCOL_VERSION,
      type: "event",
      runId: this.runId,
      payload: { name, ...details },
    });
  }

  private write(message: ProtocolMessage): void {
    this.socket.write(encodeMessage(message));
  }
}

function readEventType(event: unknown): string {
  return isObject(event) && typeof event.type === "string" ? event.type : "";
}

function readToolName(event: unknown): string {
  if (!isObject(event) || !isObject(event.toolCall)) {
    return "";
  }
  return typeof event.toolCall.name === "string" ? event.toolCall.name : "";
}

function readToolResult(
  event: unknown,
): Record<string, JsonValue> | undefined {
  if (!isObject(event) || !isObject(event.result)) {
    return undefined;
  }
  const details = event.result.details;
  return isObject(details)
    ? (details as Record<string, JsonValue>)
    : undefined;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readTokenUsage(event: unknown): Record<string, JsonValue> {
  if (!isObject(event) || !Array.isArray(event.messages)) {
    return {};
  }
  let input = 0;
  let output = 0;
  let totalTokens = 0;
  for (const message of event.messages) {
    if (!isObject(message) || !isObject(message.usage)) {
      continue;
    }
    input += numeric(message.usage.input);
    output += numeric(message.usage.output);
    totalTokens += numeric(message.usage.totalTokens);
  }
  return { input, output, totalTokens };
}

function numeric(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}
