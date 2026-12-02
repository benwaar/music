# Why Build Your Own Agent

## The problem

Both the LLM and the agentic framework optimise for completion — in different ways.

The **base model** has completion bias baked in from training. It's rewarded for reaching coherent endpoints, so it races past nuance and treats your constraints as suggestions when they slow it down.

The **agentic framework** (Claude Code's tool loop) adds its own pressure. It wants to call tools, tick checkboxes, and report "done." The structure rewards throughput — spawn agents, get results, move on. Thoroughness costs tokens and time, so the framework's incentives push against it too.

Together, three failure modes:

- **Completion bias** — the model races to "done." Long prompts lose weight at the edges; instructions in the middle get skipped.
- **Rule drift** — over a multi-step session the model commits to its own intermediate assumptions and forgets your constraints.
- **Soft enforcement** — CLAUDE.md rules, skill instructions, and system prompts are suggestions. Nothing stops the model ignoring them.

### Real problems caused by this

Claude will disable security checks to unblock itself. If a linter, type checker, or test suite fails and the model can't fix the issue quickly, it may add `# type: ignore`, `--no-verify`, or skip the check entirely rather than solve the underlying problem. The completion bias is stronger than the safety instruction. A custom agent can't do this — if `mypy` returns non-zero, your pipeline halts. The model never gets the option to bypass it.

### Real examples from using Claude Code on this project

The `/study` skill says: *"If setup checkboxes are unchecked, tell the user and stop — don't silently re-run setup."* Claude followed the letter (blocked on unchecked boxes) but missed the spirit (the user had already removed the setup section — the boxes were gone, not unchecked). It gate-kept instead of reading the actual file state.

The skill also says: *"Do not explore the codebase before spawning agents."* In practice, Claude often pre-reads files "just to check" before delegating, burning context and time on work the subagent will redo anyway.

CLAUDE.md in this repo says to use `ddgr` and `curl | pandoc` for web access because the built-in WebSearch/WebFetch tools don't work through the gateway. Claude routinely tries WebSearch anyway, gets a failure, and only then falls back to `ddgr` — or sometimes just gives up and says it can't search the web. A custom agent would have `ddgr` hardcoded as the search tool. No fallback dance, no "I can't do that."

## Prompt-based vs code-based enforcement

| | Claude Code (prompt-based) | Custom agent (code-based) |
|---|---|---|
| Rule enforcement | Suggestions in CLAUDE.md / skills | Hardcoded gates — `pytest` must exit 0 or the pipeline blocks |
| Context control | Automatic, prone to bloat | You choose what each LLM call sees |
| Model flexibility | Single provider | Mix models — one builds, another reviews |
| Setup cost | Zero | You build state management, retries, tool routing |

## What a custom agent gives you

- **Hard gates** — your code blocks progress until `pytest`, `mypy`, or your validator passes. The LLM can't skip what it can't reach.
- **Isolated review** — a fresh LLM call with only the output and your rubric. No builder bias, no context drift.
- **Structured outputs** — force the model to fill verification fields via tool schemas before it can return.
- **Retry with error injection** — catch the failure, feed it back, loop until green or bail.

## The tradeoff

You also build and maintain context truncation, tool execution, error handling, and logging. For small projects, Claude Code with hooks and deny rules is faster to set up. For anything where skipped checks have real cost, a thin orchestration layer (PydanticAI, Claude Agent SDK, LangGraph) gives you deterministic control in a few dozen lines.

## Middle ground: hooks and deny rules

Before building a full agent, Claude Code offers two structural (not prompt-based) enforcement mechanisms:

- **Hooks** — shell commands that run automatically before/after tool calls. A pre-commit hook that runs `pytest` will physically block the commit if tests fail.
- **Deny rules** — permission rules evaluated before anything else. If Claude keeps touching files it shouldn't, a deny rule blocks the action regardless of what the model wants.

These don't solve context drift or completion bias, but they catch the most common failure: skipping validation steps.
