export const PROTOCOL_VERSION = "pi-review-runtime/v1";
export const MAX_FRAME_BYTES = 16 * 1024 * 1024;

export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export interface ProtocolMessage {
  protocol: typeof PROTOCOL_VERSION;
  type: string;
  runId: string;
  payload: Record<string, JsonValue>;
}

export interface ReviewToolSpec {
  capability: string;
  implementationId: string;
  implementationVersion: string;
  providerBacked: boolean;
  description: string;
  inputSchema: Record<string, JsonValue>;
}

export interface StartPayload {
  taskId: string;
  traceId: string;
  fieldKeys: string[];
  image: {
    mimeType: "image/png";
    base64: string;
    width: number;
    height: number;
  };
  model: {
    id: string;
    api: "openai-responses" | "openai-completions";
    baseUrl: string;
  };
  tools: ReviewToolSpec[];
  budgets: {
    maxTurns: number;
    maxToolCalls: number;
    maxProviderToolCalls: number;
    timeoutMs: number;
  };
  manifestDigest: string;
}

export interface AgentLike {
  subscribe(listener: (event: unknown) => void | Promise<void>): () => void;
  prompt(
    text: string,
    images?: Array<{ type: "image"; data: string; mimeType: string }>,
  ): Promise<void>;
  abort(): void;
}

export type AgentFactory = (options: {
  start: StartPayload;
  tools: unknown[];
  beforeToolCall: (event: unknown) => Promise<{ block: boolean; reason?: string }>;
  afterToolCall: (event: unknown) => Promise<unknown>;
}) => AgentLike;
