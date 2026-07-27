import { describe, expect, it } from "vitest";

import { decodeMessage, parseStartPayload } from "./protocol.js";
import { PROTOCOL_VERSION, type JsonValue } from "./types.js";

function startPayload(): Record<string, JsonValue> {
  return {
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
      id: "test-model",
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
    ],
    budgets: {
      maxTurns: 8,
      maxToolCalls: 20,
      maxProviderToolCalls: 8,
      timeoutMs: 180_000,
    },
    manifestDigest: "digest",
  };
}

describe("Pi JSONL 协议", () => {
  it("拒绝错误协议版本", () => {
    expect(() =>
      decodeMessage(
        JSON.stringify({
          protocol: "pi-review-runtime/v2",
          type: "start",
          runId: "run-1",
          payload: {},
        }),
      ),
    ).toThrow("不支持的协议版本");
  });

  it("拒绝期望文本泄露和系统工具", () => {
    expect(() =>
      parseStartPayload({ ...startPayload(), expectedText: "不能发送" }),
    ).toThrow("禁止包含 expectedText");
    const payload = startPayload();
    payload.tools = [
      {
        capability: "bash",
        implementationId: "builtin",
        implementationVersion: "1",
        providerBacked: false,
        description: "禁止",
        inputSchema: {},
      },
    ];
    expect(() => parseStartPayload(payload)).toThrow("生产工具未获允许");
  });

  it("接受固定版本的最小 start 合同", () => {
    const message = decodeMessage(
      JSON.stringify({
        protocol: PROTOCOL_VERSION,
        type: "start",
        runId: "run-1",
        payload: startPayload(),
      }),
    );
    expect(parseStartPayload(message.payload).taskId).toBe("task-1");
  });
});
