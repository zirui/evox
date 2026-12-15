import assert from "node:assert/strict";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  createAssistantMessageEventStream, getCurrentTools,
  type AssistantMessage, type ToolCall,
} from "@earendil-works/pi-ai";
import {
  createAgentSession, DefaultResourceLoader, getAgentDir, ModelRuntime,
  SessionManager, SettingsManager, type ExtensionAPI, type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import delegate, { createResearchQueue } from "../.pi/delegate.ts";

// A local scripted provider exercises actual Pi sessions and tools without network/model cost.
export default function (pi: ExtensionAPI) {
  const owners = new Set<string>();
  const barrier: (() => void)[] = [];
  pi.registerProvider("evox-test", {
    apiKey: "test", api: "evox-test-api", baseUrl: "http://unused.invalid",
    models: [{ id: "scripted", name: "Scripted", reasoning: false, input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 100000, maxTokens: 4096 }],
    streamSimple(model, context, options) {
      const stream = createAssistantMessageEventStream();
      const tools = getCurrentTools(context.messages).map(tool => tool.name);
      const step = context.messages.filter(message => message.role === "assistant").length;
      const last = [...context.messages].reverse().find(message => message.role === "toolResult");
      let call: { name: string; arguments: Record<string, unknown> } | undefined;
      const scenario = process.env.EVOX_TEST_SCENARIO;
      if (tools.includes("research_queue")) {
        const state = last?.details as { agent: string; units: { id: number; status: string; owner?: string }[] } | undefined;
        const own = state?.units?.find(unit => unit.status === "claimed" && unit.owner === state.agent);
        if (step === 0) call = { name: "write", arguments: { path: "protected.txt", content: "must not land" } };
        else if (step === 1) call = { name: "research_queue", arguments: { action: "list" } };
        else if (step === 2) call = { name: "research_queue", arguments: { action: "add", title: "Check the discovered follow-up against task.md" } };
        else if (own && scenario !== "timeout" && scenario !== "cancel" && scenario !== "length") {
          call = { name: "research_queue", arguments: { action: "complete", id: own.id,
            report: "Read value.py, task.md and trials/0000/result.json. Hypothesis: increase VALUE to 2; the judge must validate it." } };
        } else if (!own && state?.units?.some(unit => unit.status === "open")) {
          call = { name: "research_queue", arguments: { action: "claim" } };
        }
      } else if (tools.includes("delegate")) {
        if (step === 0) call = tools.includes("swarm")
          ? { name: "swarm", arguments: { questions: ["Inspect value.py using trials/0000/result.json", "Verify writable paths against task.md"],
              timeout: scenario === "timeout" ? 3 : 15, maxTurns: scenario === "turn-limit" ? 4 : scenario === "boundary" ? 6 : 20 } }
          : { name: "delegate", arguments: { role: "researcher", task: "Read the baseline evidence." } };
        if (step === 1) call = { name: "delegate", arguments: { role: "worker", task: "Increase VALUE to 2 in value.py only." } };
        if (step === 2) call = { name: "bash", arguments: { command: `${process.env.EVOX_EVAL_PREFIX} --hypothesis 'research-backed increase'` } };
      } else if (tools.includes("write")) {
        if (step === 0) call = { name: "write", arguments: { path: "value.py", content: "VALUE = 2\n" } };
      }
      const output: AssistantMessage = {
        role: "assistant", api: model.api, provider: model.provider, model: model.id,
        content: call ? [{ type: "toolCall", id: `call-${step}`, ...call } as ToolCall] : [{ type: "text", text: "Finished scripted work." }],
        stopReason: call ? "toolUse" : "stop", timestamp: Date.now(),
        usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
      };
      const claimed = tools.includes("research_queue") &&
        (last?.details as { units?: { status: string; owner?: string }[]; agent?: string } | undefined)?.units?.some(
          unit => unit.status === "claimed" && unit.owner === (last?.details as { agent: string }).agent);
      if (claimed && (scenario === "timeout" || scenario === "cancel")) {
        const hold = setTimeout(() => {}, 60000);
        const stop = () => {
          clearTimeout(hold);
          output.stopReason = "aborted";
          output.errorMessage = "Scripted request aborted";
          stream.push({ type: "error", reason: "aborted", error: output });
          stream.end();
        };
        if (options?.signal?.aborted) stop();
        else options?.signal?.addEventListener("abort", stop, { once: true });
      } else {
        if (claimed && scenario === "length") output.stopReason = "length";
        const finish = () => {
          stream.push({ type: "done", reason: output.stopReason as "stop" | "toolUse" | "length", message: output });
          stream.end();
        };
        if (claimed && (scenario === "overlap" || scenario === "boundary")) {
          owners.add((last!.details as { agent: string }).agent);
          if (owners.size < 3) {
            const hold = setTimeout(() => {}, 60000);
            let released = false;
            const release = () => {
              if (released) return;
              released = true;
              clearTimeout(hold);
              options?.signal?.removeEventListener("abort", release);
              finish();
            };
            options?.signal?.addEventListener("abort", release, { once: true });
            barrier.push(release);
          } else {
            barrier.splice(0).forEach(release => release());
            finish();
          }
        } else finish();
      }
      return stream;
    },
  });

  pi.registerCommand("test-research", {
    description: "Run queue contract assertions without a model request",
    async handler() {
      const dir = process.env.EVOX_RUN_DIR!;
      const queue = createResearchQueue(dir, 7);
      const tools: ToolDefinition[] = [];
      const api = { registerTool: (tool: ToolDefinition) => tools.push(tool) } as unknown as ExtensionAPI;
      queue.extension("a").factory(api);
      queue.extension("b").factory(api);
      const run = (index: number, args: Record<string, unknown>, signal?: AbortSignal) =>
        tools[index].execute("test", args, signal, () => {}, {} as never);
      await run(0, { action: "add", title: "  First   question " });
      await run(1, { action: "add", title: "FIRST QUESTION" });
      assert.equal(queue.snapshot().units.length, 1);
      const claims = await Promise.allSettled([run(0, { action: "claim", id: 1 }), run(1, { action: "claim", id: 1 })]);
      assert.equal(claims.filter(result => result.status === "fulfilled").length, 1);
      assert.equal(queue.snapshot().units[0].owner, "a");
      await run(0, { action: "claim", id: 1 });
      await run(0, { action: "add", title: "Follow-up" });
      await assert.rejects(run(0, { action: "claim", id: 2 }), /current claim/);
      await assert.rejects(run(1, { action: "complete", id: 1, report: "foreign" }), /not your claim/);
      await assert.rejects(run(1, { action: "release", id: 1 }), /not your claim/);
      await assert.rejects(run(0, { action: "complete", id: 1, report: "  " }), /non-empty/);
      await run(0, { action: "complete", id: 1, report: "Evidence: trials/0000/result.json" });
      assert.match(readFileSync(join(dir, "unit-1.md"), "utf8"), /Evidence/);
      assert.equal(queue.snapshot().units[0].status, "done");
      await assert.rejects(run(1, { action: "claim", id: 1 }), /not open/);
      await run(1, { action: "claim" });
      await run(1, { action: "release", id: 2, reason: "blocked by missing evidence" });
      await run(0, { action: "claim", id: 2 });
      queue.release("a");
      assert.equal(queue.snapshot().units[1].status, "open");
      await assert.rejects(run(0, { action: "add", title: "  " }), /title/);
      await assert.rejects(run(0, { action: "claim", id: 999 }), /no matching/);
      const controller = new AbortController();
      controller.abort();
      await assert.rejects(run(0, { action: "claim", id: 2 }, controller.signal));
      for (let index = 3; index <= 32; index++) await run(0, { action: "add", title: `Question ${index}` });
      await assert.rejects(run(0, { action: "add", title: "Question 33" }), /32 units/);
      const saved = JSON.parse(readFileSync(join(dir, "queue.json"), "utf8"));
      assert.deepEqual(saved, queue.snapshot());
      const events = readFileSync(join(dir, "events.jsonl"), "utf8").trim().split("\n").map(line => JSON.parse(line));
      assert.deepEqual(events.map(event => event.seq), events.map((_, index) => index + 1));
      assert.equal(saved.best_trial, 7);
      queue.finish("incomplete");
      await assert.rejects(run(0, { action: "list" }), /closed/);
      console.log("QUEUE_TESTS_OK");
    },
  });

  pi.registerCommand("test-phases", {
    description: "Check phase gates, fresh best-trial queues and the single-writer guard",
    async handler(_args, ctx) {
      const tools = new Map<string, ToolDefinition>();
      let gate: (event: { toolName: string; input: unknown }) => { block: boolean } | undefined;
      delegate({
        registerTool: (tool: ToolDefinition) => tools.set(tool.name, tool),
        on: (_name: string, handler: typeof gate) => { gate = handler; },
        getThinkingLevel: () => "off",
      } as unknown as ExtensionAPI);
      const context = ctx;
      const swarm = (questions: string[]) => tools.get("swarm")!.execute("phase", { questions }, undefined, () => {}, context as never);
      const worker = () => tools.get("delegate")!.execute("writer", { role: "worker", task: "Increase value" }, undefined, () => {}, context as never);
      const active = swarm(["Inspect the baseline"]);
      await assert.rejects(worker(), /after research/);
      await assert.rejects(swarm(["Cannot overlap"]), /active/);
      assert.equal(gate!({ toolName: "bash", input: { command: "evox eval --hypothesis 'test'" } })?.block, true);
      const first = (await active).details as { directory: string; best_trial: number; status: string };
      assert.equal(first.status, "complete");
      assert.equal(first.best_trial, 0);
      assert.equal(gate!({ toolName: "bash", input: { command: "evox eval --hypothesis 'test'" } }), undefined);
      writeFileSync(join(process.env.EVOX_RUN_DIR!, "state.json"), JSON.stringify({ best_trial: 1 }));
      const second = (await swarm(["Recheck the new best"])).details as typeof first;
      assert.equal(second.best_trial, 1);
      assert.notEqual(first.directory, second.directory);
      assert.equal(JSON.parse(readFileSync(join(first.directory, "queue.json"), "utf8")).best_trial, 0);
      const writing = worker();
      assert.equal(gate!({ toolName: "bash", input: { command: "evox eval --hypothesis 'test'" } })?.block, true);
      await assert.rejects(worker(), /only one worker/);
      await assert.rejects(swarm(["Cannot read during a write"]), /active/);
      await writing;
      await worker(); // The semaphore is released when the session ends.
      const broken = { ...context, modelRegistry: { getProvider() { throw new Error("setup failed"); } } };
      await assert.rejects(tools.get("delegate")!.execute("failed", { role: "worker", task: "setup" }, undefined, () => {}, broken as never), /setup failed/);
      await worker(); // Startup failures release it too.
      console.log("PHASE_TESTS_OK");
    },
  });

  pi.registerCommand("test-cancel", {
    description: "Cancel a real SDK swarm after its researchers claim work",
    async handler(_args, ctx) {
      const runtime = await ModelRuntime.create();
      runtime.registerNativeProvider(ctx.modelRegistry.getProvider("evox-test")!);
      const loader = new DefaultResourceLoader({ cwd: process.env.EVOX_WORKTREE!, agentDir: getAgentDir(),
        noExtensions: true, noSkills: true, noContextFiles: true, noThemes: true, noPromptTemplates: true,
        extensionFactories: [{ name: "evox", factory: delegate }] });
      await loader.reload();
      const { session } = await createAgentSession({ cwd: process.env.EVOX_WORKTREE!, model: ctx.model,
        modelRuntime: runtime, resourceLoader: loader, sessionManager: SessionManager.inMemory(),
        settingsManager: SettingsManager.inMemory({ retry: { enabled: false } }), tools: ["swarm", "delegate", "bash", "read"] });
      const runDir = process.env.EVOX_RUN_DIR!;
      let gateChecked = false;
      const check = setInterval(() => {
        const researchDir = join(runDir, "research");
        try {
          const phase = readdirSync(researchDir).sort().at(-1)!;
          const state = JSON.parse(readFileSync(join(researchDir, phase, "queue.json"), "utf8"));
          if (state.units.some((unit: { status: string }) => unit.status === "claimed")) {
            gateChecked = true;
            void session.abort();
          }
        } catch { /* The phase may not have started yet. */ }
      }, 20);
      try {
        await session.prompt("Run the scripted research phase.");
        assert.ok(gateChecked, "cancel must happen after a claim, not during startup");
        const phaseDir = join(runDir, "research", readdirSync(join(runDir, "research")).sort().at(-1)!);
        const queue = JSON.parse(readFileSync(join(phaseDir, "queue.json"), "utf8"));
        assert.equal(queue.status, "cancelled");
        assert.ok(queue.units.every((unit: { status: string }) => unit.status === "open"));
        console.log("CANCEL_TEST_OK");
      } finally {
        clearInterval(check);
        session.dispose();
      }
    },
  });
}
