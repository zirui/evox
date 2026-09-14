# Evox development rules

- Keep the core domain-neutral: no kernel, model, GPU, Slurm, or metric-specific branches.
- The task judge is the only source of correctness and score evidence.
- Keep one Pi primary and native delegation; do not add per-role process transports or a backend matrix.
- Keep one writer per worktree. Researcher and reviewer remain read-only.
- Prefer a task-local judge over new framework abstractions.
- Keep the directory tree shallow and code readable in one pass.
