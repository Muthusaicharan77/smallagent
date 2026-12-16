# Pi checks (Task 1)

- `replay.json`: `python -m smallagent.cli replay --input out/reference-airline.json` on the
  published tau2-bench v0.2.0 airline results (`gpt-4.1-2025-04-14`, 4 trials). 50 tasks,
  200 episodes, pass^1..4 = 0.56, 0.4567, 0.42, 0.40, equal to the published aggregation.
- `platform.json`: `python -m smallagent.cli doctor --target pi`.
