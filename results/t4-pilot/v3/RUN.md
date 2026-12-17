# t4-pilot, third run: prefix cache and faster decoding

- Platform: Kaggle, private notebook arrydauror/smallagent-pilot, version 3, GPU T4 x2
- Commit: a44a786b217574e12748db0d9ea43cf555500457, 2026-12-17
- 0.79 hours wall time = 1.57 GPU-hours (two T4s reserved)
- 79 tests passed on GPU. Greedy outputs with the faster attention and with the reused prefix were
  identical to the original ones on the test prompts.
- 12 of 12 episodes completed at 158.5 s per episode (458.5 s in v2): 2.9x faster. Several episodes
  took a different course than in v2, so this compares workloads of similar, not equal, length.
- Decoding at 7,000 context tokens, 4B: 0.065 s per token, 0.103 s before.
- Rewards here come from single episodes on reserved pilot tasks. They are not results.
