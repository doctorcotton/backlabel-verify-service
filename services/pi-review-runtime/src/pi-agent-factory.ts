import { Agent } from "@earendil-works/pi-agent-core";
import {
  streamSimple as streamOpenAICompletions,
} from "@earendil-works/pi-ai/api/openai-completions";
import {
  streamSimple as streamOpenAIResponses,
} from "@earendil-works/pi-ai/api/openai-responses";
import type { Model, StreamFunction } from "@earendil-works/pi-ai";

import type { AgentFactory } from "./types.js";

const ZERO_COST = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
};

export const createPiAgent: AgentFactory = ({
  start,
  tools,
  beforeToolCall,
  afterToolCall,
}) => {
  const model: Model<"openai-responses" | "openai-completions"> = {
    id: start.model.id,
    name: start.model.id,
    api: start.model.api,
    provider: "backlabel-gateway",
    baseUrl: start.model.baseUrl,
    reasoning: false,
    input: ["text", "image"],
    cost: ZERO_COST,
    contextWindow: 128_000,
    maxTokens: 8_192,
  };
  const streamFn =
    start.model.api === "openai-responses"
      ? streamOpenAIResponses
      : streamOpenAICompletions;
  return new Agent({
    initialState: {
      systemPrompt: buildSystemPrompt(),
      model,
      thinkingLevel: "off",
      tools,
    },
    streamFn: streamFn as StreamFunction,
    getApiKey: () => {
      const value = process.env.BACKLABEL_PI_AGENT_API_KEY?.trim();
      if (!value) {
        throw new Error("缺少 BACKLABEL_PI_AGENT_API_KEY");
      }
      return value;
    },
    toolExecution: "sequential",
    beforeToolCall,
    afterToolCall,
    transport: "sse",
    maxRetryDelayMs: 10_000,
  });
};

function buildSystemPrompt(): string {
  return [
    "你是标签图像的证据编排器，只能使用已提供的认证工具。",
    "你看不到期望文本，不得猜测或自由编写识别结论。",
    "先规划切块，再检查、识别和裁决；最终必须调用 review.submit。",
    "review.submit 只能引用已有 decision/evidence ID；证据不足时必须 abstain。",
    "不得请求 shell、文件、网络或未列出的工具。",
  ].join("\n");
}
