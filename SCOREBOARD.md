# Amazon Ergo 1.0 scoreboard

How Ergo did on every issue the board agent worked on. Code by `global.amazon.ergo-1.0`; independent review by Claude Opus 5.5 (read-only). Updated automatically when an agent run ends and on every merge to the default branch. Numbers come from the harness's own test runs and the reviewer's verdicts, not from the model's claims.

## Totals

| Issues | Merged | First try: tests pass | First try: Opus approves | Avg Opus quality score (first → final) | Avg review rounds to approval | Avg blocker+major findings / issue | Human `/fix` requests |
|---|---|---|---|---|---|---|---|
| 0 | 0 | – | – | – | – | – | 0 |

## Per issue (newest first)

| Issue | Use case | Outcome | First try: tests | First try: Opus | Opus score (first → final) | Rounds to approval | Findings B / M / m / n | `/fix` | Sub-tasks | Commits | Turns | Agent time | MR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *no agent runs yet* | | | | | | | | | | | | | |

## How to read this

- **First try: tests**: the harness re-ran the use case's `verify` commands after Ergo's first session and all passed.
- **First try: Opus**: Claude Opus 5.5's first verdict on the merge request (`approve` or `changes`).
- **Opus score**: Claude Opus 5.5's quality score out of 100 on its first and its last review. It's the average of five 1–5 scores (correctness, tests, scope and safety, code quality, docs) × 20, computed by the harness. Opus only reviews and scores: it never changes the code.
- **Rounds to approval**: Opus review rounds until it approved (each extra round = Ergo fixed the findings and Opus reviewed again).
- **Findings**: all Opus findings on the issue by severity: blocker / major / minor / nit.
- **`/fix`**: follow-up requests from people (not counting the reviewer's own fix rounds).
- **Sub-tasks / Commits / Turns**: planned vs completed sub-tasks, commits Ergo made, and model turns, summed over every run for the issue.
- **Outcome**: merged, approved but not merged (auto-merge off or blocked), needs human (still not approved after the fix rounds), merge conflict (left to a human), draft (tests failed), failed (no change or an error), closed (MR closed without merging).
- Raw data: `runs/<issue>.json` on this branch; also `scoreboard.csv`.
