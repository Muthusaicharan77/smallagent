# Decisions

Agreed with the candidate on 2026-12-16, before any code. These are pre-approved; anything
outside them is a new question. Where a decision differs from `docs/spec.md`, the decision wins.

## Repo
- Name `smallagent`, GitHub `Muthusaicharan77/smallagent`, **public from the start**, so Kaggle and
  Colab notebooks clone it at a pinned commit (no code ZIP uploads; replaces the spec's
  `smallagent.zip` handoff).
- Licence MIT for the code. Keep the τ²-bench (MIT) and Qwen / ToolACE (Apache-2.0) notices with
  anything reused.
- Commit after each passing step, push to `main` after each finished task. Never force-push.

## Compute and timeline
- Target: about **one week** of calendar time. Budget **about 50 GPU-hours** in total (spec: 96).
- Platforms: **Kaggle and Google Colab (free tier) in parallel.** Kaggle for dual-T4 jobs (local
  14B simulator + agent, trace generation); Colab for single-T4 jobs (QLoRA training, pilots,
  single-T4 evaluation where it fits). Colab limits are unpublished and may queue; it is extra
  capacity, not a dependency.
- Cap per saved run: 9 wall hours (spec). Check remaining quota before every run; stop and ask if
  a run does not fit.
- Claude drives Kaggle and Colab through the Pi's Chrome on his signed-in accounts: creates
  private notebooks, sets GPU and Internet, runs and saves versions, attaches earlier outputs,
  downloads result files (metrics, plots, small artifacts) into `results/`. He handles phone or
  identity verification, terms, secrets and account settings.
- Checkpoints and large artifacts stay in private Kaggle outputs / private Kaggle datasets (or the
  Colab session's Drive only if he approves Drive use later), never in Git.

## Scope trims (overrides of the spec, to fit the week)
- Teacher traces: target **70–90 accepted training traces per domain** (spec 100–135), with the
  holdout of 8 per domain unchanged. Yield floor and stop rules scale accordingly: stop if any
  domain cannot reach 70 within the data budget.
- Evaluation: the **6-task panel** per domain (spec's reduced panel), 3 seeds, 2 languages.
- **Batched inference pilot:** T4 tries running several conversations concurrently on one model
  server (a deviation from the spec's "one prompt at a time per model"). Adopt it only if the
  pilot shows identical per-conversation outputs under greedy decoding on fixtures and a real
  speed-up; otherwise keep the spec's single-stream setup.
- If budget still runs short, cut in spec order: repeat export and extended Pi demo first, then
  two teacher-only epochs instead of three. Both languages and three seeds are always kept.

## Gemini
- Allowed, decided at T7: he reads his AI Studio free-tier limits and adds `GEMINI_API_KEY` to
  Kaggle Secrets himself (billing off). Gemini is the simulated customer only if the free quota
  covers the panel within the spec's gate; otherwise Qwen3-14B simulates and Gemini is only the
  hosted comparison arm. Only public benchmark and synthetic content is sent.

## README claims and done
- README wording: drafted at T8, **he approves it then**.
- Definition of done: as in the spec. Below-reference or null results are published as measured.
- Remote Control: not needed; he follows at the Pi.

## Added 2026-12-16 (Task 2)
- Colab notebooks mount his Google Drive and keep outputs and checkpoints in `My Drive/smallagent/out`.

## Added 2026-12-17 (Task 5, approved by him)
- **Training token cap:** 10,240 for teacher traces (`data.teacher_max_tokens`), 4,096 for ToolACE.
  The policy and tool schemas alone take about 4,700 (airline), 4,600 (retail) and 7,100 (telecom)
  tokens, so the spec's 4,096 cap would reject every teacher trace. The training pilot checks
  memory and time at 10,240 tokens first; if it does not fit one T4 or the 12 GPU-hour budget, stop and ask.
- **ToolACE:** only about 470-590 complete English tool episodes exist, not 2,024. The 24 holdout
  rows and the first training rows are complete episodes; call-only rows (request and correct call)
  fill training up to 2,000. The counts of both kinds are reported.

## Added 2026-12-17 (Task 4, approved by him)
- **Setup GPU budget:** 10 GPU-hours instead of 5, counting each reserved T4. The project total stays 50.
  One run of at most 90 minutes measures the faster decoding. If the evaluation still does not fit, stop and ask.

## Added 2026-12-17 (inference engine, approved by him)
- **vLLM:** test vLLM 0.10.2 as the inference engine, with the 4B in FP16 and Qwen3-14B-AWQ as the 14B, because the
  Transformers engine projects to 43-52 GPU-hours of evaluation against 13 planned. Every arm uses the same engine.
- One test run of at most 60 minutes. Setup GPU budget: 12 GPU-hours (was 10); project total stays 50.
- Adopt it only if it is at least 2.5x faster than 158.5 s per conversation (63 s or less). Otherwise stop and ask.

## Fast version, 2026-12-17 (approved by him; replaces earlier scope where they differ)
- vLLM was tested and failed. The project's own Transformers engine is used, with the prefix cache, one
  conversation at a time.
- **Arms:** base 4B, teacher-only fine-tuned 4B, 14B teacher. Cut: mixed arm (ToolACE training) and the hosted Gemini arm.
- **Simulated customer:** Qwen3-14B for every arm. Gemini is not used, so no API key is needed.
- **Training data:** about 40 accepted teacher conversations per domain (at least 30) plus 8 holdouts.
- **Evaluation:** 4 tasks per domain, English and German, three seeds: 72 conversations per arm, 216 in total.
- **Cut for now, can be added later:** GGUF export, Raspberry Pi demo and recording.
- **GPU budget, two T4s counted as two:** setup 12, traces 10, training 7, evaluation 21. Total stays 50.
- With 12 tasks only large differences can be shown. Results are published as measured, including a null result.

## Added 2026-12-24 (approved by him)
- Second teacher session with the working instructions (`--guided`), Qwen3-14B stays the teacher. Trace
  budget 12 GPU-hours (was 10), training 5 (was 7, so two passes over the data instead of three). Total stays 50.
- Claude and APIGen-MT-5k were considered as teachers or data and not used (terms: competing-model clauses).
- A 30B-class teacher (Qwen3-32B or Qwen3-30B-A3B, 4-bit, split over both T4s) may be piloted after this session.
