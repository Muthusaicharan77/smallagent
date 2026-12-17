# t4-pilot, first attempt (failed, no valid timings)

- Platform: Kaggle, private notebook arrydauror/smallagent-pilot, version 1, GPU T4 x2
- Commit: 7f4dfed2b7fe2e8a45dc00e85e421b25a38d2949, 2026-12-16/17, 36 minutes
- Result: 0 of 24 episodes completed. Every one ended in CUDA out of memory.
- Cause: SDPA fell back to the math kernel, which builds the full attention matrix (4,874 tokens
  squared x 40 heads x 4 bytes = the 3.54 GiB allocation that failed). Fixed in `use_efficient_attention`.
- The `batching` entry in pilot.json compares failed episodes and must not be used.
