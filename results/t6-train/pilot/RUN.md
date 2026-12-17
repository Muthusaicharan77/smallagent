# t6-train, training pilot

- Platform: Kaggle, private notebook arrydauror/smallagent-train, version 1, GPU T4 x2 (training uses one)
- Commit: cc4101b016f55eeba18939cc38544f9fad7969f5, 2026-12-17
- 0.83 hours wall time = 1.66 GPU-hours
- 12 optimizer steps of 4 synthetic 10,240-token examples (10% labelled): 223 s per step (median and p90),
  peak 8.06 GB, no skipped steps. Training at the 10,240-token cap fits one T4.
- Stop and resume at step 8 (checkpoint at 4): same steps, rows and learning rates; largest loss
  difference 0.0018 on losses near 12 (spec tolerance 0.001, see the ruling in the ledger).
