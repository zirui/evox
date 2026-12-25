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
  const boardCommand = process.env.EVOX_BOARD_COMMAND;
  const workers: string[] = JSON.parse(process.env.EVOX_WORKERS ?? "[]");
  const runtime = ModelRuntime.create();
  let workerActive = false;

  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    const command = String((event.input as { command?: unknown }).command ?? "").trim();
    const hasShellControl = /[\n;&|`$<>]/.test(command);
    const readOnly = isReadOnlyGit(command);
    const formal = !workerActive && !hasShellControl && evalPrefix && (workers.length
      ? command === evalPrefix + " --next"
      : command.startsWith(evalPrefix + " --hypothesis "));
    if (!readOnly && !formal && !(boardCommand && command === boardCommand)) {
      return { block: true, reason: "The primary may only inspect git, read its configured Evox board, or invoke the formal judge." };
    }
  });

  pi.registerTool({
    name: "delegate",
    label: "Delegate",
    description: "Delegate to an Evox role. In swarm mode one worker call runs all writers concurrently.",
    parameters: Type.Object({
      role: StringEnum(ROLES),
      task: Type.String({ description: "Complete assignment with relevant paths and evidence" }),
    }),
    async execute(_id, params, signal, _update, ctx) {
      const writing = params.role === "worker";
      const swarm = writing && workers.length > 0;
      const role = swarm ? "swarm" : params.role;
      const path = resolve(root, ".pi", "agents", `${role}.md`);
      const parsed = parseFrontmatter<Record<string, string>>(await readFile(path, "utf8"));
      const tools = parsed.frontmatter.tools.split(",").map((item) => item.trim());
      if (writing && workerActive) throw new Error("workers already active");
      if (writing) workerActive = true;
      try {
        const paths = swarm ? workers : [worktree];
        // Wait for every writer to stop before allowing another round, even on failure.
        const results = await Promise.allSettled(paths.map(run));
        const text = results.map((result) => {
          if (result.status === "rejected") throw result.reason;
          return result.value;
        }).join("\n");
        return { content: [{ type: "text", text }], details: { role: params.role } };
      } finally {
        if (writing) workerActive = false;
      }

      async function run(cwd: string, index: number) {
        const loader = new DefaultResourceLoader({
          cwd,
          agentDir: getAgentDir(),
          noExtensions: true,
          noPromptTemplates: true,
          noThemes: true,
          systemPrompt: parsed.body,
          extensionFactories: writing ? [] : [readOnlyGate],
        });
        await loader.reload();
        const { session } = await createAgentSession({
          cwd,
          model: ctx.model,
          thinkingLevel: pi.getThinkingLevel(),
          modelRuntime: await runtime,
          resourceLoader: loader,
          sessionManager: SessionManager.inMemory(cwd),
          tools,
        });
        const abort = () => void session.abort();
        signal?.addEventListener("abort", abort, { once: true });
        try {
          const context = swarm ? `Worker ${index + 1} in ${cwd}. Forum command: ${boardCommand}\n` : "";
          await session.prompt(context + params.task);
          const message = [...session.messages].reverse().find((item) => item.role === "assistant");
          const text = message?.content
            .filter((item) => item.type === "text")
            .map((item) => item.text)
            .join("\n") ?? "(no output)";
          return swarm ? `${cwd}: ${text}` : text;
        } finally {
          session.dispose();
          signal?.removeEventListener("abort", abort);
        }
      }
    },
  });
}
