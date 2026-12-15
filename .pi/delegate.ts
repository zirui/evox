import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import {
  createAgentSession,
  DefaultResourceLoader,
  getAgentDir,
  ModelRuntime,
  parseFrontmatter,
  SessionManager,
  type ExtensionAPI,
  type InlineExtension,
} from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const ROLES = ["researcher", "profiler", "reviewer", "worker"] as const;
const isReadOnlyGit = (command: string) => !/[\n;&|`$<>]/.test(command) &&
  ["git diff", "git status", "git log", "git show"].some(
    (prefix) => command === prefix || command.startsWith(prefix + " "),
  );
const readOnlyGate: InlineExtension = {
  name: "evox-read-only",
  factory(api) {
    api.on("tool_call", (event) => {
      if (event.toolName === "bash") {
        const command = String((event.input as { command?: unknown }).command ?? "").trim();
        if (!isReadOnlyGit(command)) return { block: true, reason: "read-only role" };
      }
      if (event.toolName === "edit" || event.toolName === "write") {
        return { block: true, reason: "read-only role" };
      }
    });
  },
};

export default function (pi: ExtensionAPI) {
  const root = resolve(process.env.EVOX_ROOT ?? ".");
  const worktree = resolve(process.env.EVOX_WORKTREE ?? ".");
  const evalPrefix = process.env.EVOX_EVAL_PREFIX ?? "";
  const runtime = ModelRuntime.create();
  let workerActive = false;

  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    const command = String((event.input as { command?: unknown }).command ?? "").trim();
    const hasShellControl = /[\n;&|`$<>]/.test(command);
    const readOnly = isReadOnlyGit(command);
    const formal = !hasShellControl && evalPrefix && command.startsWith(evalPrefix + " --hypothesis ");
    if (!readOnly && !formal) {
      return { block: true, reason: "The primary may only inspect git or invoke the formal Evox judge." };
    }
  });

  const researchers = Number(process.env.EVOX_RESEARCHERS ?? 1);
  if (researchers > 1) pi.registerTool({
    name: "swarm",
    label: "Research swarm",
    description: "Investigate distinct questions with read-only researchers. Include evidence paths in each question.",
    executionMode: "sequential",
    reachesTools: () => ["delegate"],
    parameters: Type.Object({ questions: Type.Array(Type.String({ minLength: 1 }), { minItems: 1 }) }),
    async execute(_id, { questions }, signal, _update, ctx) {
      const queue = [...new Set(questions.map(q => q.trim()))];
      if (queue.includes("")) throw new Error("empty research question");
      const results = new Array<string>(queue.length);
      let next = 0;
      await Promise.all(Array.from({ length: Math.min(researchers, queue.length) }, async () => {
        while (next < queue.length && !signal?.aborted) {
          const i = next++;
          const report = await ctx.executeTool("delegate", { role: "researcher", task: queue[i] }, { signal });
          const text = report.result.content.filter(part => part.type === "text").map(part => part.text).join("\n");
          results[i] = `${queue[i]}\n${report.isError ? "Research failed: " : ""}${text}`;
        }
      }));
      signal?.throwIfAborted();
      return { content: [{ type: "text", text: results.join("\n\n") }], details: { questions: queue } };
    },
  });

  pi.registerTool({
    name: "delegate",
    executionMode: "sequential",
    label: "Delegate",
    description: "Run one Evox researcher, profiler, reviewer, or worker in an isolated in-process Pi session.",
    parameters: Type.Object({
      role: StringEnum(ROLES),
      task: Type.String({ description: "Complete assignment with relevant paths and evidence" }),
    }),
    async execute(_id, params, signal, _update, ctx) {
      if (params.role === "worker" && workerActive) throw new Error("only one worker may run at a time");
      const path = resolve(root, ".pi", "agents", `${params.role}.md`);
      const parsed = parseFrontmatter<Record<string, string>>(await readFile(path, "utf8"));
      const tools = parsed.frontmatter.tools.split(",").map((item) => item.trim());
      const loader = new DefaultResourceLoader({
        cwd: worktree,
        agentDir: getAgentDir(),
        noExtensions: true,
        noPromptTemplates: true,
        noThemes: true,
        systemPrompt: parsed.body,
        extensionFactories: params.role === "worker" ? [] : [readOnlyGate],
      });
      await loader.reload();
      const { session } = await createAgentSession({
        cwd: worktree,
        model: ctx.model,
        thinkingLevel: pi.getThinkingLevel(),
        modelRuntime: await runtime,
        resourceLoader: loader,
        sessionManager: SessionManager.inMemory(worktree),
        tools,
      });
      const abort = () => void session.abort();
      signal?.addEventListener("abort", abort, { once: true });
      if (params.role === "worker") workerActive = true;
      try {
        await session.prompt(params.task);
        const message = [...session.messages].reverse().find((item) => item.role === "assistant");
        const text = message?.content
          .filter((item) => item.type === "text")
          .map((item) => item.text)
          .join("\n") ?? "(no output)";
        return { content: [{ type: "text", text }], details: { role: params.role } };
      } finally {
        session.dispose();
        signal?.removeEventListener("abort", abort);
        if (params.role === "worker") workerActive = false;
      }
    },
  });
}
