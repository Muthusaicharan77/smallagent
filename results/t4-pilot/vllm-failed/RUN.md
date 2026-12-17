# t4-pilot, vLLM test (failed, vLLM not adopted)

- Platform: Kaggle, private notebook arrydauror/smallagent-pilot, version 4, GPU T4 x2
- Commit: a4d85abcfb0459b7013af171d76c9563ca22d01f, 2026-12-17
- 0.37 hours wall time = 0.74 GPU-hours
- vLLM 0.10.2, Qwen3-4B-Instruct-2507 in FP16 (agent), Qwen3-14B-AWQ (simulated user), six conversations at once
- One conversation finished, in 598 s. Two failed and the run stopped itself.
- Speed: vLLM has no flash attention on a T4 and chose its FlexAttention backend. The 4B produced at most
  about 12 tokens per second in total across up to six conversations, or roughly 0.5 s per token for each.
  smallagent's own engine decodes about 15 tokens per second for one conversation (0.065 s per token).
- Crash: a PyTorch CUDA-graph error in the 4B server ("Expected curr_block->next == nullptr").
