import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import {
  createAgentSession,
  DefaultResourceLoader,
  defineTool,
  getAgentDir,
  ModelRuntime,
  parseFrontmatter,
  SessionManager,
  truncateHead,
  type ExtensionAPI,
  type InlineExtension,
} from "@earendil-works/pi-coding-agent";
import { StringEnum, type AssistantMessage } from "@earendil-works/pi-ai";
import { Type } from "typebox";

type Unit = {
  id: number;
  title: string;
  status: "open" | "claimed" | "done";
  owner?: string;
  report?: string;
  reason?: string;
};

// One Pi process owns a phase. Synchronous mutations make claims atomic across its sessions.
export function createResearchQueue(directory: string, bestTrial: number) {
  const units: Unit[] = [];
  let status = "running";
  let sequence = 0;
  const snapshot = () => ({ best_trial: bestTrial, status, units: units.map(unit => ({ ...unit })) });
  const save = (action: string, agent: string, unit?: Unit) => {
    writeFileSync(join(directory, "queue.json.tmp"), JSON.stringify(snapshot(), null, 2) + "\n");
    renameSync(join(directory, "queue.json.tmp"), join(directory, "queue.json"));
    appendFileSync(join(directory, "events.jsonl"), JSON.stringify({
      seq: ++sequence, action, agent, unit: unit ? { ...unit } : undefined,
    }) + "\n");
  };
  const add = (title: string, agent: string) => {
    if (status !== "running") throw new Error("research phase is closed");
    title = title.trim().replace(/\s+/g, " ");
    if (!title || title.length > 240) throw new Error("title must contain 1-240 characters");
    const existing = units.find(unit => unit.title.toLowerCase() === title.toLowerCase());
    if (existing) return existing;
    if (units.length >= 32) throw new Error("research phase is limited to 32 units");
    const unit: Unit = { id: units.length + 1, title, status: "open" };
    units.push(unit);
    save("add", agent, unit);
    return unit;
  };
  const release = (agent: string) => {
    for (const unit of units.filter(unit => unit.status === "claimed" && unit.owner === agent)) {
      unit.status = "open";
      delete unit.owner;
      unit.reason = "researcher exited";
      save("release", agent, unit);
    }
  };
  save("start", "primary");
  return {
    add,
    release,
    snapshot,
    finish(reason: string) {
      status = reason;
      save("finish", "primary");
    },
    extension(agent: string) {
      return {
        name: "evox-research-queue",
        factory(api: ExtensionAPI) {
          api.registerTool({
            name: "research_queue",
            label: "Research queue",
            description: "Shared research work: list, add(title), claim(id optional), complete(id, report), release(id, reason). One claim per researcher. Complete means investigated, never judge approval. Reports must cite source and formal artifact paths. Output is capped at 50KB/2000 lines; full state is in queue.json.",
            executionMode: "sequential",
            parameters: Type.Object({
              action: StringEnum(["list", "add", "claim", "complete", "release"] as const),
              id: Type.Optional(Type.Integer({ minimum: 1 })),
              title: Type.Optional(Type.String({ minLength: 1, maxLength: 240 })),
              report: Type.Optional(Type.String({ minLength: 1, maxLength: 12000 })),
              reason: Type.Optional(Type.String({ maxLength: 1000 })),
            }),
            async execute(_id, params, signal) {
              signal?.throwIfAborted();
              if (status !== "running") throw new Error("research phase is closed");
              if (params.action === "add") {
                add(params.title ?? "", agent);
              } else if (params.action !== "list") {
                const unit = params.id === undefined && params.action === "claim"
                  ? units.find(item => item.status === "open")
                  : units.find(item => item.id === params.id);
                if (!unit) throw new Error("no matching research unit");
                if (params.action === "claim") {
                  if (unit.status === "claimed" && unit.owner === agent) {
                    // Repeating a claim is harmless.
                  } else {
                    if (unit.status !== "open") throw new Error("unit is not open");
                    if (units.some(item => item.status === "claimed" && item.owner === agent)) {
                      throw new Error("finish or release your current claim first");
                    }
                    unit.status = "claimed";
                    unit.owner = agent;
                    delete unit.reason;
                    save("claim", agent, unit);
                  }
                } else {
                  if (unit.status !== "claimed" || unit.owner !== agent) throw new Error("unit is not your claim");
                  if (params.action === "complete") {
                    const report = params.report?.trim();
                    if (!report) throw new Error("complete requires a non-empty report");
                    unit.report = join(directory, `unit-${unit.id}.md`);
                    writeFileSync(unit.report, report + "\n");
                    unit.status = "done";
                  } else {
                    unit.status = "open";
                    delete unit.owner;
                    unit.reason = params.reason?.trim() || "released";
                  }
                  save(String(params.action), agent, unit);
                }
              }
              const state = { agent, ...snapshot() };
              const text = truncateHead(JSON.stringify(state, null, 2)).content;
              return { content: [{ type: "text", text: `${text}\nFull queue: ${join(directory, "queue.json")}` }], details: state };
            },
          });
        },
      };
    },
  };
}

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
  let workerActive = false;
  let research: { queue: ReturnType<typeof createResearchQueue>; maxTurns: number } | undefined;
  let phase = 0;

  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    const command = String((event.input as { command?: unknown }).command ?? "").trim();
    if ((research || workerActive) && !isReadOnlyGit(command)) {
      return { block: true, reason: "Finish research and writing before formal evaluation." };
    }
    const hasShellControl = /[\n;&|`$<>]/.test(command);
    const readOnly = isReadOnlyGit(command);
    const formal = !hasShellControl && evalPrefix && command.startsWith(evalPrefix + " --hypothesis ");
    if (!readOnly && !formal) {
      return { block: true, reason: "The primary may only inspect git or invoke the formal Evox judge." };
    }
  });

  const researchers = Number(process.env.EVOX_RESEARCHERS ?? 1);
  if (!Number.isInteger(researchers) || researchers < 1) throw new Error("EVOX_RESEARCHERS must be positive");
  if (researchers > 1) pi.registerTool({
    name: "swarm",
    label: "Research swarm",
    description: "Run a bounded research phase on a shared queue. Researchers discover, add, claim and report work autonomously. Seed distinct questions with formal artifact paths. No candidate writes or judge calls during research. Defaults: 300 seconds, 20 turns per researcher, at most 32 units. Full reports are saved; output is capped at 50KB/2000 lines.",
    executionMode: "sequential",
    parameters: Type.Object({
      questions: Type.Array(Type.String({ minLength: 1, maxLength: 240 }), { minItems: 1, maxItems: 32 }),
      timeout: Type.Optional(Type.Integer({ minimum: 1, maximum: 3600 })),
      maxTurns: Type.Optional(Type.Integer({ minimum: 1, maximum: 100 })),
    }),
    async execute(_id, { questions, timeout = 300, maxTurns = 20 }, signal, _update, ctx) {
      signal?.throwIfAborted();
      if (workerActive || research) throw new Error("another write or research phase is active");
      const runDir = process.env.EVOX_RUN_DIR;
      if (!runDir) throw new Error("EVOX_RUN_DIR is required for research");
      const state = JSON.parse(readFileSync(join(runDir, "state.json"), "utf8"));
      const parent = join(runDir, "research");
      mkdirSync(parent, { recursive: true });
      let directory: string;
      do { directory = join(parent, String(++phase).padStart(4, "0")); } while (existsSync(directory));
      mkdirSync(directory);
      const queue = createResearchQueue(directory, state.best_trial);
      try {
        for (const question of questions) queue.add(question, "primary");
      } catch (error) {
        queue.finish("error");
        throw error;
      }
      research = { queue, maxTurns };
      const deadline = AbortSignal.timeout(timeout * 1000);
      const phaseSignal = signal ? AbortSignal.any([signal, deadline]) : deadline;
      try {
        const reports = await Promise.allSettled(Array.from({ length: researchers }, async (_, slot) => {
          // Nested sequential tools would queue whole peers; dispatch only these read-only sessions directly.
          const report = await delegateTool.execute(`${_id}/researcher-${slot + 1}`, {
            role: "researcher",
            task: `Investigate the shared research queue for best trial ${state.best_trial}.\nQueue: ${directory}\nUse research_queue list first, claim before investigating, add newly discovered questions, and complete with evidence-backed reports. Read other unit reports to avoid duplicate work. Release blocked work with a reason. If no worthwhile open work remains, return; do not poll or wait. Candidate files are read-only.`,
          }, phaseSignal, _update, ctx);
          const text = report.content.filter(part => part.type === "text").map(part => part.text).join("\n");
          writeFileSync(join(directory, `researcher-${slot + 1}.md`), text + "\n");
          return { researcher: slot + 1, isError: report.isError, report: join(directory, `researcher-${slot + 1}.md`) };
        }));
        const results = reports.map((report, slot) => report.status === "fulfilled" ? report.value : {
          researcher: slot + 1, isError: true, error: String(report.reason),
        });
        queue.finish(signal?.aborted ? "cancelled" : deadline.aborted ? "timeout" :
          results.some(result => result.isError) ? "error" :
          queue.snapshot().units.some(unit => unit.status !== "done") ? "incomplete" : "complete");
        signal?.throwIfAborted();
        const details = { directory, ...queue.snapshot(), researchers: results };
        const text = truncateHead(JSON.stringify(details, null, 2)).content;
        return { content: [{ type: "text", text: `${text}\nRead the unit reports before selecting one hypothesis. Research completion is not judge approval. Full queue: ${join(directory, "queue.json")}` }], details };
      } finally {
        research = undefined;
      }
    },
  });

  const delegateTool = defineTool({
    name: "delegate",
    executionMode: "sequential",
    label: "Delegate",
    description: "Run one Evox researcher, profiler, reviewer, or worker in an isolated in-process Pi session.",
    parameters: Type.Object({
      role: StringEnum(ROLES),
      task: Type.String({ description: "Complete assignment with relevant paths and evidence" }),
    }),
    async execute(_id, params, signal, _update, ctx) {
      signal?.throwIfAborted();
      if (params.role === "worker" && (workerActive || research)) throw new Error("only one worker may run, after research ends");
      if (params.role === "worker") workerActive = true;
      const activeResearch = params.role === "researcher" ? research : undefined;
      let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
      const abort = () => { void session?.abort(); };
      let turnLimitReached = false;
      try {
        const path = resolve(root, ".pi", "agents", `${params.role}.md`);
        const parsed = parseFrontmatter<Record<string, string>>(await readFile(path, "utf8"));
        const tools = parsed.frontmatter.tools.split(",").map((item) => item.trim());
        const extensions = params.role === "worker" ? [] : [readOnlyGate];
        if (activeResearch) {
          tools.push("research_queue");
          extensions.push(activeResearch.queue.extension(_id));
          let turns = 0;
          extensions.push({
            name: "evox-research-limit",
            factory(api) {
              api.on("turn_end", (event, context) => {
                if (++turns >= activeResearch.maxTurns && !(event.message.role === "assistant" && event.message.stopReason === "stop")) {
                  turnLimitReached = true;
                  context.abort();
                }
              });
            },
          });
        }
        const loader = new DefaultResourceLoader({
          cwd: worktree,
          agentDir: getAgentDir(),
          noExtensions: true,
          noPromptTemplates: true,
          noThemes: true,
          systemPrompt: parsed.body,
          extensionFactories: extensions,
        });
        await loader.reload();
        signal?.throwIfAborted();
        const runtime = await ModelRuntime.create({ signal });
        const provider = ctx.model && ctx.modelRegistry.getProvider(ctx.model.provider);
        if (provider) runtime.registerNativeProvider(provider);
        ({ session } = await createAgentSession({
          cwd: worktree,
          model: ctx.model,
          thinkingLevel: pi.getThinkingLevel(),
          modelRuntime: runtime,
          resourceLoader: loader,
          sessionManager: SessionManager.inMemory(worktree),
          tools,
        }));
        let message: AssistantMessage | undefined;
        session.subscribe(event => {
          if (event.type === "message_end" && event.message.role === "assistant") message = event.message;
        });
        signal?.addEventListener("abort", abort, { once: true });
        signal?.throwIfAborted();
        await session.prompt(params.task);
        const text = message?.content
          .filter((item) => item.type === "text")
          .map((item) => item.text)
          .join("\n") ?? "(no output)";
        const failed = message && ["error", "aborted", "length"].includes(message.stopReason);
        return { content: [{ type: "text", text: message?.errorMessage || text }], details: { role: params.role }, isError: Boolean(!message || failed || signal?.aborted || turnLimitReached) };
      } finally {
        session?.dispose();
        signal?.removeEventListener("abort", abort);
        activeResearch?.queue.release(_id);
        if (params.role === "worker") workerActive = false;
      }
    },
  });
  pi.registerTool(delegateTool);
}
