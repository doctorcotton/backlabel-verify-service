import {
  MAX_FRAME_BYTES,
  PROTOCOL_VERSION,
  type JsonValue,
  type ProtocolMessage,
  type StartPayload,
} from "./types.js";

const FORBIDDEN_TOOLS = new Set(["bash", "read", "write", "edit"]);
const ALLOWED_CAPABILITIES = new Set([
  "blocks.plan_and_split",
  "blocks.inspect",
  "blocks.recognize",
  "blocks.referee",
  "review.submit",
]);

export function encodeMessage(message: ProtocolMessage): string {
  return `${JSON.stringify(message)}\n`;
}

export function decodeMessage(line: string): ProtocolMessage {
  if (Buffer.byteLength(line) > MAX_FRAME_BYTES) {
    throw new Error("协议帧超过 16 MiB");
  }
  const raw: unknown = JSON.parse(line);
  if (!isRecord(raw)) {
    throw new Error("协议帧必须是 JSON 对象");
  }
  if (raw.protocol !== PROTOCOL_VERSION) {
    throw new Error(`不支持的协议版本: ${String(raw.protocol)}`);
  }
  if (typeof raw.type !== "string" || typeof raw.runId !== "string") {
    throw new Error("协议帧缺少 type 或 runId");
  }
  if (!isRecord(raw.payload)) {
    throw new Error("协议 payload 必须是 JSON 对象");
  }
  return raw as unknown as ProtocolMessage;
}

export function parseStartPayload(
  payload: Record<string, JsonValue>,
): StartPayload {
  if (JSON.stringify(payload).includes("expectedText")) {
    throw new Error("start payload 禁止包含 expectedText");
  }
  const start = payload as unknown as StartPayload;
  if (
    typeof start.taskId !== "string" ||
    typeof start.traceId !== "string" ||
    !Array.isArray(start.fieldKeys) ||
    !Array.isArray(start.tools) ||
    !isRecord(start.image) ||
    start.image.mimeType !== "image/png" ||
    typeof start.image.base64 !== "string" ||
    !isRecord(start.model) ||
    !isRecord(start.budgets)
  ) {
    throw new Error("start payload 合同不完整");
  }
  const imageBytes = Buffer.byteLength(start.image.base64, "base64");
  if (imageBytes > MAX_FRAME_BYTES) {
    throw new Error("预览图片超过 16 MiB");
  }
  for (const tool of start.tools) {
    if (
      FORBIDDEN_TOOLS.has(tool.capability) ||
      !ALLOWED_CAPABILITIES.has(tool.capability)
    ) {
      throw new Error(`生产工具未获允许: ${tool.capability}`);
    }
  }
  for (const [name, value] of Object.entries(start.budgets)) {
    if (!Number.isInteger(value) || value <= 0) {
      throw new Error(`预算必须为正整数: ${name}`);
    }
  }
  return start;
}

export function isRecord(value: unknown): value is Record<string, JsonValue> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
