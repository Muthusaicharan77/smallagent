# Problem log

Problems met while building SmallAgent: what happened, the cause, what was done and what it cost.
GPU-hours count every reserved T4, so one hour on Kaggle's T4 x2 is 2 GPU-hours.
New problems are added at the end.

## Summary

| # | Date | Problem | Status |
|---|---|---|---|
| 1 | 16 Dec | Kaggle setup failed, and the error stayed hidden | fixed |
| 2 | 16 Dec | Test discovery failed on Kaggle | fixed |
| 3 | 16 Dec | Results could not be read from Kaggle through the browser | fixed with the Kaggle CLI |
| 4 | 17 Dec | Pilot v1: all 24 conversations ran out of GPU memory | fixed |
| 5 | 17 Dec | The failed pilot kept running and wrote a meaningless comparison | fixed |
| 6 | 17 Dec | The training token limit would have rejected every teacher conversation | fixed, limit raised |
| 7 | 17 Dec | ToolACE had about 470 complete English tool episodes, not 2,024 | worked around |
| 8 | 17 Dec | Malformed ToolACE rows crashed the parser or taught the wrong call format | fixed |
| 9 | 17 Dec | Pilot v2: batching gave little speed and ran out of memory | batching dropped |
| 10 | 17 Dec | Conversations took 7.6 minutes each | 2.9x faster, not enough |
| 11 | 17 Dec | GPU-hours were undercounted and the setup budget was exceeded | corrected |
| 12 | 17 Dec | The evaluation does not fit its GPU budget | open |
| 13 | 17 Dec | The Pi cannot run the PyTorch tests | worked around |
| 14 | 17 Dec | No live view of Kaggle runs from the command line | worked around |
| 15 | 17 Dec | vLLM was slower than our own engine on a T4, and crashed | vLLM dropped |
| 16 | 17 Dec | The teacher produced no usable airline and few telecom conversations | fix ready, not run yet |

## Details

**1. Kaggle setup failed, and the error stayed hidden.**
Kaggle's system Python has no `ensurepip`, so creating the virtual environment failed. The script
carried on, because `set -e` is ignored inside `&&` chains. Fix: install `uv` with `pip --target`, and
run every notebook command with `bash -euo pipefail` and `;` between steps.

**2. Test discovery failed on Kaggle.**
`tests/` is not a Python package, so discovery with a top-level directory failed. Fix: put the
repo on `sys.path` and discover `tests/` directly.

**3. Results could not be read from Kaggle through the browser.**
Kaggle shows notebook output in a frame from another origin, which the browser tools cannot read.
Fix: the official Kaggle command-line tool, wrapped in `smallagent/kaggle_push.py`.

**4. Pilot v1: all 24 conversations ran out of GPU memory (about 1.2 GPU-hours).**
A T4 has no flash attention. Transformers passed Qwen's grouped key/value heads to PyTorch in a form
that the memory-efficient kernel rejects, so PyTorch fell back to the kernel that builds the full attention
matrix: 3.5 GiB for one layer at 4,900 tokens. Fix: `use_efficient_attention` expands the heads and
disables that fallback, so a new one raises an error. A GPU test checks memory at 12,000 tokens.
The earlier batching check had used short prompts and missed this.

**5. The failed pilot kept running and wrote a meaningless comparison.**
It went through every conversation although all failed, then compared the timing of failed episodes.
Fix: a pilot stops after two consecutive model errors. The v1 numbers are kept but marked invalid.

**6. The training token limit would have rejected every teacher conversation.**
The spec allowed 4,096 tokens per example. The policy and tool descriptions alone take about
4,700 (airline), 4,600 (retail) and 7,100 (telecom). Found before any conversations were generated.
Fix: 10,240 tokens for teacher conversations. Whether that fits one T4 in training is not measured yet.

**7. ToolACE had about 470 complete English tool episodes, not 2,024.**
The spec assumed enough examples with a request, call, result and answer. Fix: 429 complete episodes
plus 1,571 rows with only the request and the correct call. Both counts are reported.

**8. Malformed ToolACE rows.**
Some tool schemas had unexpected shapes and crashed the parser. Some final answers were
themselves calls in ToolACE's bracket format, which would have taught the model the wrong format.
Fix: both kinds are rejected and counted.

**9. Pilot v2: batching gave little speed and ran out of memory.**
With four conversations at a time, the 4B model was only 1.3x faster, and two long prompts together
did not fit the 14B model on a T4. The run stopped there. Fix: one conversation at a time with this engine.

**10. Conversations took 7.6 minutes each (pilot v2, 5.7 GPU-hours).**
The server re-read the whole conversation at every turn, and each generated token copied the full
key/value history in every layer. Fix: reuse the cache between turns, attend without copying for
single tokens, and grow the cache in place. Outputs were identical on the test prompts. Pilot v3
(1.57 GPU-hours): 158.5 s per conversation, 2.9x faster. Almost all of the gain per token came from
the attention change; the in-place cache added nothing measurable.

**11. GPU-hours were undercounted and the setup budget was exceeded.**
The running total counted session time, but the spec counts each reserved T4. About 7 GPU-hours had
been used against a limit of 5 when this was noticed. Fix: corrected the count, stopped, and asked before
the next run. The setup budget was raised.

**12. The evaluation does not fit its GPU budget.**
The plan has 13 GPU-hours. The measured speed projects to 43, or 52 with a margin. The spec's
estimate of 0.5 to 3 minutes per conversation was not based on a measurement. vLLM was tested and
did not help (problem 15).

**13. The Pi cannot run the PyTorch tests.**
It has no PyTorch and about 1.5 GB of free disk. Fix: those tests run on Kaggle CPU sessions, which use
no GPU allowance, before any GPU run.

**14. No live view of Kaggle runs from the command line.**
The CLI returned an empty log while a run was active. Fix: read the live log on the Kaggle page.

**15. vLLM was slower than our own engine on a T4, and crashed (0.74 GPU-hours).**
vLLM was expected to be 3 to 5x faster. That estimate came from newer GPUs. The T4 has no flash attention,
so vLLM 0.10.2 fell back to a slower backend: at most about 12 tokens per second in total for the 4B model
across six conversations, against about 15 for one conversation with our engine. Then PyTorch's CUDA-graph code
crashed the 4B server. vLLM was dropped.

**16. The teacher produced no usable airline and few telecom conversations (6.3 GPU-hours).**
Usable training tasks: retail 23 of 30, telecom 5 of 29, airline 0 of 28. The rejected conversations were read
and the checks were right. The 14B invented card IDs from the last digits a customer gave, changed
bookings without asking for confirmation, and changed the customer's first phone line instead of the one
they named. Fix: extra working instructions for the teacher while it writes conversations. They are not
saved in the training rows and no model sees them in the evaluation.

## What to do differently

- Measure the speed of one real conversation before setting budgets for the whole project.
- Test memory at the real prompt length, not with short test prompts.
- Check data assumptions (row counts, token lengths) while writing the spec.
- Count GPU-hours the same way in the budget and in the running total.
- Before adopting an engine, check which attention code it uses on the actual GPU, not only whether the GPU is supported.

**17. Working instructions did not fix airline (5.99 GPU-hours).**
Second session, teacher told to look up the customer, never invent IDs, confirm, then write once.
Retail and telecom holdouts reached their targets and telecom training rose from 5 to 14, but airline
stayed at 0 of 112 attempts: the 14B still skipped confirmation (44), wrote the wrong changes (37) or
ended in the wrong state (31). The 14B cannot produce airline training data with this setup.
