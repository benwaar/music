---
name: next
description: "Execute NEXT.md — spawn agents, build, test, review, write explainers. Usage: /next"
---

# /next — Execute NEXT.md

1. Read `NEXT.md`. Pick up at the first unchecked `[ ]` item.
2. Spawn **sonnet** subagents (`model: "sonnet"`). One per independent item.
   - Directive prompts: "Read X. Write Y. Run tests. Tick `[x]` on item N in NEXT.md."
   - Include the NEXT.md path and which boxes are theirs.
3. Run `./run.sh pytest tests/` — must be green.
4. Review the diff for bugs and style.
5. Write one explainer per new concept in `explainers/`.
6. Check every box is ticked. Do not claim done otherwise — list what was skipped.
7. Do not commit unless asked.
