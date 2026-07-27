import type { Socket } from "node:net";

import type { JsonValue, ProtocolMessage, ReviewToolSpec } from "./types.js";
import { PROTOCOL_VERSION } from "./types.js";

interface PendingCall {
  resolve: (value: HostToolResult) => void;
  reject: (error: Error) => void;
}

export interface HostToolResult {
  ok: boolean;
  result?: Record<string, JsonValue>;
  error?: string;
  cached?: boolean;
}

export class HostToolRelay {
  readonly pending = new Map<string, PendingCall>();

  constructor(
    private readonly socket: Socket,
    private readonly runId: string,
  ) {}

  createTool(spec: ReviewToolSpec): unknown {
    return {
      name: toolName(spec),
      label: spec.capability,
      description: spec.description,
      parameters: spec.inputSchema,
      executionMode: "sequential",
      execute: async (
        toolCallId: string,
        argumentsValue: Record<string, JsonValue>,
        signal?: AbortSignal,
      ) => {
        const result = await this.callHost(
          toolCallId,
          spec,
          argumentsValue,
          signal,
        );
        if (!result.ok) {
          throw new Error(result.error ?? "Python Host 工具执行失败");
        }
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(result.result ?? {}),
            },
          ],
          details: {
            ...(result.result ?? {}),
            cacheHit: result.cached ?? false,
          },
          terminate: spec.capability === "review.submit",
        };
      },
    };
  }

  acceptResult(message: ProtocolMessage): void {
    const toolCallId = message.payload.toolCallId;
    if (typeof toolCallId !== "string") {
      throw new Error("tool_result 缺少 toolCallId");
    }
    const pending = this.pending.get(toolCallId);
    if (!pending) {
      return;
    }
    this.pending.delete(toolCallId);
    const ok = message.payload.ok;
    const result = message.payload.result;
    const resolved: HostToolResult = {
      ok: ok === true,
      cached: message.payload.cached === true,
    };
    if (typeof result === "object" && result !== null && !Array.isArray(result)) {
      resolved.result = result as Record<string, JsonValue>;
    }
    if (typeof message.payload.error === "string") {
      resolved.error = message.payload.error;
    }
    pending.resolve(resolved);
  }

  abortAll(reason: string): void {
    for (const pending of this.pending.values()) {
      pending.reject(new Error(reason));
    }
    this.pending.clear();
  }

  private callHost(
    toolCallId: string,
    spec: ReviewToolSpec,
    argumentsValue: Record<string, JsonValue>,
    signal?: AbortSignal,
  ): Promise<HostToolResult> {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new Error("工具调用已取消"));
        return;
      }
      this.pending.set(toolCallId, { resolve, reject });
      const onAbort = () => {
        this.pending.delete(toolCallId);
        reject(new Error("工具调用已取消"));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      this.socket.write(
        `${JSON.stringify({
          protocol: PROTOCOL_VERSION,
          type: "tool_call",
          runId: this.runId,
          payload: {
            toolCallId,
            capability: spec.capability,
            implementationId: spec.implementationId,
            implementationVersion: spec.implementationVersion,
            arguments: argumentsValue,
          },
        })}\n`,
        (error) => {
          if (!error) {
            return;
          }
          signal?.removeEventListener("abort", onAbort);
          this.pending.delete(toolCallId);
          reject(error);
        },
      );
    });
  }
}

export function toolName(spec: ReviewToolSpec): string {
  return `${spec.capability}@${spec.implementationId}`;
}
