declare module "@earendil-works/pi-agent-core" {
  export class Agent {
    constructor(options: Record<string, unknown>);
    subscribe(listener: (event: unknown) => void | Promise<void>): () => void;
    prompt(
      text: string,
      images?: Array<{ type: "image"; data: string; mimeType: string }>,
    ): Promise<void>;
    abort(): void;
  }
}
