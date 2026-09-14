# Evox development rules

- Keep the core domain-neutral: no kernel, model, GPU, Slurm, or metric-specific branches.
- The task judge is the only source of correctness, score, and profile evidence.
- Every optimization decision must cite evaluation or profiling artifacts; unmeasured intuition is only a hypothesis.
- Keep one Pi primary and native delegation; do not add per-role process transports or a backend matrix.
- Keep one writer per worktree. Researcher, profiler, and reviewer remain read-only.
- Prefer a task-local judge over new framework abstractions.
- Keep the directory tree shallow and code readable in one pass.
