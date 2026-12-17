# t4-pilot, second attempt

- Platform: Kaggle, private notebook arrydauror/smallagent-pilot, version 2, GPU T4 x2
- Date: 2026-12-17, 2.85 hours wall time = 5.7 GPU-hours (two T4s reserved)
- Concurrency 1: 12 of 12 episodes completed, no malformed call arguments, 458.5 s per episode.
  The 14B simulator ran telecom user tools (17 calls). Peak memory 14.1 GB (14B agent), 5.4 GB (4B).
- Concurrency 4: stopped. The six base episodes finished in 2,497 s (3,224 s at concurrency 1, 1.3x
  faster); then two batched 14B prompts ran out of memory. Batching is not used.
- Timing: decoding cost grew with the context (about 0.018 s per token per 1,000 context tokens
  for the 4B, 0.025 s for the 14B), so cache and attention handling, not the model, set the pace.
- Rewards here come from single episodes on reserved pilot tasks. They are not results.
