# SmallAgent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how much QLoRA fine-tuning on execution-filtered teacher traces helps a 4B open
model as a τ²-bench customer-service agent, against its base, its 14B teacher and a hosted model,
in English and German, and ship the tuned model as a local GGUF + MCP demo.

**Architecture:** A Python package `smallagent` with one CLI (`python -m smallagent.cli <stage>`).
Pure logic (metrics, selection, masks, data rules, reports, MCP demo) is tested on the Pi with
`unittest`; everything that needs τ²-bench, CUDA or model weights runs in thin Kaggle/Colab
notebooks that clone this public repo at a pinned commit and call one CLI stage per saved session.
Artifacts move between sessions as private Kaggle outputs/datasets; only small result files come
back into `results/`.

**Tech Stack:** Python 3.13 (Pi, CI) / 3.11.13 (Kaggle, Colab), τ²-bench v0.2.0, PyTorch 2.8.0+cu126,
Transformers 4.57.6, PEFT 0.18.1, bitsandbytes 0.48.2, LiteLLM 1.83.11, llama.cpp b13382, MCP SDK
1.26.0, FastAPI 0.124.4, uv 0.10.12.

**Spec:** `docs/spec.md` (build spec) with overrides in `docs/decisions.md`. Where they differ,
**decisions.md wins**. Read both before any task.

## Global Constraints

- CPython, model revisions and library pins as in spec "Environment"; harness imported only in Kaggle/Colab modules (never at import time of `smallagent/__init__.py`, `cli.py`, `report.py`, `data.py` rules, `mcp_server.py`, `demo.py`).
- Revisions: Qwen3-4B-Instruct-2507 `cdbee75f17c01a7cc42f958dc650907174af0554`; Qwen3-14B `40c069824f4251a91eefaf281ebe4c544efd3e18`; Qwen3-8B fallback `b968826d9c46dd6066d109eabc6255188de91218`; ToolACE `6bda777c88d21e5a204703c1ee45597a8fa4f734`; τ² tag `v0.2.0` commit `f8de30c298689cbe0117d76a378e7315a17e5bd8`; llama.cpp `b13382`.
- Caps: 4,096 training tokens; 16,384 inference input+output tokens; 384 generated tokens per call; 50 harness steps; 10 consecutive tool errors. Report cap hits. Nine wall hours per saved batch.
- Real spend USD 0. Only public benchmark/synthetic content to any API. Never train, select checkpoints or make traces from hosted outputs. No secrets in arguments or logs.
- Arm IDs `base`, `teacher-only`, `mixed`, `teacher`, `hosted`. Simulator IDs `gemini-3-flash-preview`, `qwen3-14b-nf4`, `qwen3-4b-trace-nf4` (trace generation only). One frozen simulator for the matched evaluation.
- Budget (decisions.md): about **50 GPU-hours** total: setup and pilots 5, trace generation 20, training 12, evaluation 13. Count each provisioned T4 for its reserved wall time. Check remaining quota before every run; stop and ask if a run's projection does not fit.
- Trims (decisions.md): 70–90 accepted training traces per domain, 8 holdout per domain; 6-task evaluation panel per domain; 3 seeds `17,29,43`; both languages always.
- Code reaches notebooks by `git clone https://github.com/Muthusaicharan77/smallagent` + `git checkout <commit>`; never a ZIP upload.
- Describe all tasks and the demo as simulations. Keep MIT/Apache notices with reused material. ToolACE tools are inert data, never executed.
- Tests: `python -m unittest discover -s tests -v` (Pi: `.venv/bin/python`). Commit after each passing step; push to `main` after each finished task; never force-push.

## Review Focus

1. A session is killed while an episode JSON is being written: resume must ignore `*.tmp` files and rerun that trial key, never read a half-written file. Test `test_resume_ignores_tmp` in Task 8.
2. An episode ends on the 50-step cap or 10 tool errors: it is scored reward 0 with `termination` `max_steps`/`too_many_errors`, counted in the denominator, and reported in cap hits. Test `test_cap_termination_counted` in Task 8.
3. Resume with a changed protocol (simulator ID, language prompt, caps, revisions): refuse with a message naming the differing field, never mix. Test `test_protocol_hash_mismatch` in Task 8.
4. Qwen output mixes free text and a `<tool_call>` block, or emits an empty `<think></think>` before the call: the call is parsed and the text kept as content. Test `test_text_plus_call_parsed` in Task 4.
5. The exported GGUF's chat template lacks tool-call support: the demo fails at start with a clear message instead of looping. Test `test_demo_rejects_template_without_tools` in Task 10.

---

## File Structure

As spec "Repo layout", plus:

- `notebooks/stage.ipynb` — one notebook for Kaggle and Colab (replaces `notebooks/kaggle.ipynb`): cell 1 sets `COMMIT`, `STAGE`, `ARGS`; cell 2 clones and checks out; cell 3 runs `scripts/setup_remote.sh`; cell 4 runs `.gpu/bin/python -m smallagent.cli $STAGE $ARGS`; cell 5 writes `out/` manifest.
- `scripts/setup_remote.sh` — the spec's Kaggle setup block, with `OUT_ROOT` set to `/kaggle/working/out` (Kaggle) or `/content/out` (Colab), detected by `smallagent.cli doctor`.
- `smallagent/serve.py` — loopback chat-completions server over HF generate (single-stream by default, optional micro-batching, see Task 4).
- `smallagent/paths.py` — `out_root() -> Path` (env `SMALLAGENT_OUT`, default `./out`) and atomic `write_json(path: Path, obj) -> None` (write `*.tmp`, fsync, rename).
- `results/<run-name>/` — small result files and `RUN.md` (version URL, commit, config) per remote run.

---

### Task 1: Bootstrap, pass^k and the airline replay (Pi)

**Files:**
- Create: `deps/pi.in`, `deps/pi-arm64.lock`, `configs/study.json`, `smallagent/__init__.py`, `smallagent/paths.py`, `smallagent/cli.py`, `smallagent/report.py`, `tests/test_core.py`
- Modify: `.gitignore` (already ignores `out/`)

**Interfaces:**
- Produces: `pass_at_k(outcomes: list[int], k: int) -> float` (report.py); `task_pass_at_k(trials: dict[str, list[int]], k: int, n: int) -> float` (mean over tasks, raises `ValueError` if any task has ≠ n trials); `write_json`, `out_root` (paths.py); CLI subcommand `replay --input PATH` writing `out/replay.json` = `{"tasks": 50, "episodes": 200, "pass": {"1": .., "2": .., "3": .., "4": ..}}`.
- `configs/study.json` holds every pinned revision, cap, seed, arm ID, simulator ID and the decisions.md budget numbers; later tasks read constants only from it via `load_study() -> dict` in `cli.py`.

- [ ] **Step 1: Pi environment** — run the spec's "Pi bootstrap and initial lock" block exactly (python3.13 venv, uv 0.10.12, compile `deps/pi.in` with `--only-binary :all: --generate-hashes`, sync). Expected: sync succeeds; if a wheel is missing, record the package name from the error and stop (spec T1 rule).
- [ ] **Step 2: Write failing tests** in `tests/test_core.py`:

```python
def test_pass_k(self):
    o = [1, 0, 1, 0]
    self.assertAlmostEqual(pass_at_k(o, 1), 0.5)
    self.assertAlmostEqual(pass_at_k(o, 2), 1/6)
    self.assertEqual(pass_at_k(o, 3), 0.0)
    self.assertEqual(pass_at_k(o, 4), 0.0)

def test_missing_trial(self):
    with self.assertRaises(ValueError):
        task_pass_at_k({"t1": [1, 0, 1]}, k=1, n=4)
```

- [ ] **Step 3:** Run `.venv/bin/python -m unittest tests.test_core -v`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement `pass_at_k` as `comb(s,k)/comb(n,k)` (0 when `s<k`), `task_pass_at_k`, `paths.py`, `load_study`, and `replay` (reads τ² result JSON: `simulations[*].task_id`, `.reward_info.reward`).
- [ ] **Step 5:** Run tests. Expected: PASS.
- [ ] **Step 6:** Fetch the reference file: `curl -fsSL https://raw.githubusercontent.com/sierra-research/tau2-bench/f8de30c298689cbe0117d76a378e7315a17e5bd8/data/tau2/results/final/gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json -o out/reference-airline.json`, then `.venv/bin/python -m smallagent.cli replay --input out/reference-airline.json`. Expected: `out/replay.json` with 50 tasks, 200 episodes, pass¹–⁴ = 0.56, 0.4566666667, 0.42, 0.40 within 1e-8.
- [ ] **Step 7:** llama.cpp arm64 check: download the b13382 Ubuntu arm64 CPU asset to `vendor/llama-bin-arm64/`, verify SHA-256 `e727af2ee3230fd0f9151ba1be4a147066f4af6a14b725e46fad58e412aa508d`, run `llama-server --version`. Expected: prints `b13382`. If a library or CPU feature is missing: record the loader error in `results/pi/llama-check.md` and stop to ask before any GPU spend.
- [ ] **Step 8:** Write `out/platform.json` (Python patch version, `uname -m`, RAM) via `cli doctor --target pi`. Commit `deps/ configs/ smallagent/ tests/` and push.

### Task 2: Notebook runner and remote accounts (agent via Chrome; stops for him)

**Files:**
- Create: `notebooks/stage.ipynb`, `scripts/setup_remote.sh`, `results/README.md` (format of `RUN.md`)

**Interfaces:**
- Produces: the notebook contract every remote task uses: edit cell 1 (`COMMIT`, `STAGE`, `ARGS`, `INPUTS` list of attached dataset paths), Save & Run All, read cell 5's manifest. `scripts/setup_remote.sh` exports `SMALLAGENT_OUT` and `TAU2_DATA_DIR`.

- [ ] **Step 1:** Write `scripts/setup_remote.sh` = spec Kaggle setup block, with the platform switch and `SMALLAGENT_OUT`; write `notebooks/stage.ipynb` with the five cells above. Commit and push; note the commit hash.
- [ ] **Step 2 (Chrome, Kaggle):** create private notebook `smallagent-stage` from `stage.ipynb`; Settings: GPU T4 x2, Internet on. Run cell 1–2 only with `STAGE=doctor`. Expected: clone at the commit succeeds. Read the quota shown in the editor sidebar (used / weekly, reset time) into `results/quota.md`.
- [ ] **Step 3 (Chrome, Colab):** open colab.research.google.com in the Pi Chrome. If not signed in to Google, **stop and ask him** to sign in. Upload `stage.ipynb`, set runtime T4, run cells 1–2. Expected: clone works. Record in `results/quota.md` that Colab limits are unpublished.
- [ ] **Step 4 (him):** ask: "Colab runs lose files when the session ends. May the Colab notebooks mount your Google Drive folder `smallagent/` to keep checkpoints between sessions? (Recommended: yes. If no, Colab only runs jobs that finish in one session and results are downloaded at the end.)" Record the answer in `docs/decisions.md`.
- [ ] **Step 5:** Commit `results/quota.md`, push.

### Task 3: Pin the remote runtime and load τ² tasks (Kaggle)

**Files:**
- Create: `deps/gpu.in`, `deps/export.in`, `deps/gpu.lock`, `deps/export.lock`, `smallagent/bench.py`, `tests/test_integrations.py`
- Modify: `smallagent/cli.py` (`doctor --target kaggle|colab`)

**Interfaces:**
- Produces: `load_tasks(domain: str) -> list[Task]` (pinned default `tasks.json`, sorted by task ID); `doctor` writes `out/doctor.json` (Python, torch, CUDA driver, device names, free RAM/disk, package origins).
- Integration tests are skipped unless `import tau2` succeeds (`unittest.skipUnless`).

- [ ] **Step 1:** Write `deps/gpu.in` and `deps/export.in` exactly as spec "Environment" (direct torch URL lines, harness dependency constraints from the pinned `pyproject.toml`).
- [ ] **Step 2:** Failing tests:

```python
def test_task_counts(self):
    self.assertEqual([len(load_tasks(d)) for d in ("airline", "retail", "telecom")], [50, 114, 114])

def test_default_reward_basis(self):
    t = {x.id: x for x in load_tasks("airline")}["0"]
    self.assertEqual({b.value for b in t.evaluation_criteria.reward_basis}, {"DB", "COMMUNICATE"})
```

- [ ] **Step 3:** Implement `load_tasks` and `doctor`. Commit, push.
- [ ] **Step 4 (Kaggle, `STAGE=doctor ARGS="--target kaggle --compile-locks"`):** compiles `deps/gpu.lock` and `deps/export.lock` on Kaggle, syncs, installs τ² with `--no-deps --no-build-isolation`, runs `tau2 run --help`, a CUDA tensor op, and `python -m unittest tests.test_integrations -v`. Expected: both tests PASS, `out/doctor.json` lists 2× Tesla T4. Download `deps/*.lock` and `out/doctor.json` into the repo (`results/t3-doctor/`). If the resolver fails: isolate the conflicting requirement and stop before changing a direct pin.
- [ ] **Step 5:** Commit the locks and `results/t3-doctor/RUN.md`; push. Later sessions sync from the committed locks without compiling.

### Task 4: Model transport, rollouts and the timing/batching pilot (Kaggle)

**Files:**
- Create: `smallagent/models.py`, `smallagent/serve.py`
- Modify: `smallagent/bench.py`, `smallagent/cli.py`, `tests/test_core.py`, `tests/test_integrations.py`

**Interfaces:**
- Consumes: `load_tasks`, `load_study`, `write_json`.
- Produces:
  - `parse_qwen_output(text: str) -> dict` → `{"content": str, "tool_calls": list[dict], "error": str | None}` (models.py; pure, Pi-testable).
  - `serve(model_id: str, revision: str, device: int, port: int, batch_window_ms: int = 0) -> None` (serve.py): OpenAI-compatible `/v1/chat/completions` on 127.0.0.1, NF4 + FP16 compute, SDPA, chat template with tools, greedy for agents; sampling params taken from the request for the user role.
  - `rollout(domain: str, task: Task, arm: str, lang: str, seed: int, simulator: str) -> dict` (bench.py): calls `tau2.run.run_task` with `agent="llm_agent"`, `user="user_simulator"` (en) or `"smallagent_de"` (de), `EvaluationType.ALL`, caps from study.json; returns the episode dict with the fields in spec "Repo layout".
  - `GermanUserSimulator` registered via `registry.register_user(GermanUserSimulator, "smallagent_de")`, appending exactly `Antworte in natürlichem Deutsch. Behalte IDs, Funktionsnamen, Parameterwerte und Steuerzeichen exakt bei.` to the inherited system prompt.
  - `project_quota(sim_calls: float, agent_calls: float, episodes: int, hosted_episodes: int, rpd: int, reserve: float = 0.2) -> dict` (report.py).
  - CLI `pilot [--concurrency N]` writing `out/pilot.json` key `local_eval`.

- [ ] **Step 1:** Failing Pi tests in `tests/test_core.py`:
  - `test_qwen_tool_roundtrip`: a `<tool_call>{"name":"get_order","arguments":{"n":2}}</tool_call>` parses to one call with argument `2` (int) and keeps the call ID through a fake tool-result message.
  - `test_malformed_batch`: two calls, one with broken JSON → `error == "bad_arguments"`, `tool_calls == []`.
  - `test_text_plus_call_parsed` (Review Focus 4): `"Sure.\n<think></think><tool_call>{...}</tool_call>"` → content `"Sure."`, one call.
  - `test_quota_projection`: 6 sim calls/episode, 5 agent calls/hosted episode, 900 episodes, 180 hosted → 5,400 sim + 900 agent requests; at rpd 100 with 20% reserve → 76 days; with local simulator → 11 days for hosted.
- [ ] **Step 2:** Run; expect FAIL. Implement `parse_qwen_output`, `project_quota`. Run; expect PASS. Commit.
- [ ] **Step 3:** Implement `serve.py`, `rollout`, the German subclass, the LiteLLM route to the loopback server, and per-role usage capture. With `batch_window_ms > 0`, the server groups requests arriving within the window into one left-padded `generate` call. Integration test `test_batched_equals_single` (skip without CUDA): 8 fixture prompts, greedy, `batch_window_ms=0` vs `50` with 8 concurrent clients → identical token outputs. Commit, push.
- [ ] **Step 4 (Kaggle, dual T4, `STAGE=pilot`):** for each domain its lexicographically first task, seed 17, en and de, arms `base` and `teacher`, simulator `qwen3-14b-nf4` (agent on cuda:0, simulator on cuda:1) = 12 episodes, single-stream. Then rerun the same 12 with `--concurrency 4`. Expected: 12 completed records per mode, finite timings, RSS and peak VRAM per device in `out/pilot.json`; a parsed response from each route.
- [ ] **Step 5:** Adopt batching only if `test_batched_equals_single` passed on Kaggle **and** concurrency 4 cuts wall time per episode by ≥1.5×; record the decision and numbers in `out/pilot.json["batching"]`. Otherwise single-stream. Download `out/pilot.json` to `results/t4-pilot/`, write `RUN.md`, commit, push.
- [ ] **Step 6:** If 14B fails as teacher: switch teacher to the pinned 8B and rerun Step 4. If dual T4 is unavailable: wait for a dual slot. If the 14B simulator fails the dual-T4 smoke: record that the local fallback is blocked and stop to ask.

### Task 5: Training data: ToolACE selection and teacher traces (Pi + Kaggle)

**Files:**
- Create: `smallagent/data.py`, `smallagent/train.py` (encoding only here), `docs/dataset.md`
- Modify: `smallagent/cli.py`, `tests/test_core.py`, `tests/test_integrations.py`

**Interfaces:**
- Consumes: `rollout`, `serve`, `load_tasks`, `write_json`.
- Produces:
  - `normalize_toolace(row: dict) -> dict | None` (trace row per spec: `id,source,domain,split,messages,tools,initial_hash,final_hash,checks`; `None` with a reason recorded).
  - `make_tasks(domain: str, seed: int, count: int, split: str) -> list[Task]`; splits `train` (seed 31) and `holdout` (seed 47), disjoint fixture namespaces.
  - `encode_trace(row: dict, tokenizer, max_tokens: int = 4096) -> dict | None` → `input_ids, attention_mask, labels` (padding and non-assistant labels `-100`).
  - Files `out/data/toolace.jsonl` (24 holdout + exactly 2,000 train), `out/data/teacher.jsonl`, `out/data/teacher-attempts.jsonl` (append-only ledger), `out/data/mixed.jsonl`, `out/data/counts.json`.

- [ ] **Step 1:** Failing tests (Pi where pure, integration where τ² is needed): `test_synthetic_isolation`, `test_execution_rejection` (cross-customer lookup, wrong final state, expression argument all rejected), `test_toolace_no_eval` (duplicate argument names rejected; a call `{"x": "__import__('os')"}` rejected without evaluation), `test_split_overlap` (one shared scenario hash → error), `test_assistant_only_labels` (user prompt + assistant call + tool result + final text: only assistant payload, emitted calls and their end-of-turn tokens have labels ≠ -100), `test_overlength` (a 4,097-token example → `None`; padding labels -100). Run; expect FAIL.
- [ ] **Step 2:** Implement `normalize_toolace` and `encode_trace` with the spec T5 rules verbatim (English heuristic words `the, you, your, please, can`; ASCII function names with collision rejection; ranking by SHA-256 of `31:<source id>`, ties by ID; dedupe by normalized messages+tools hash; first 24 → holdout, next exactly 2,000 → train). Run; expect PASS. Commit.
- [ ] **Step 3 (Kaggle, CPU, `STAGE=data ARGS="--source toolace"`):** expected `out/data/toolace.jsonl` with 24 + 2,000 rows and the eligible count in `counts.json`. Stop before fitting if fewer than 2,024 qualify. Review the first 10 selected rows (print in the log) and note anything odd in `docs/dataset.md`.
- [ ] **Step 4:** Implement `make_tasks` per spec T5 (retail `cancel_pending_order(order_id, "ordered by mistake")`; airline `update_reservation_baggages(...)` +1 bag on an all-paid eligible fixture; telecom `enable_roaming(customer_id, line_id)`; synthetic names; alternate direct vs ask-then-disclose requests). Integration test `test_oracle_and_noop`: oracle succeeds, no-op fails for every generated candidate. Commit, push.
- [ ] **Step 5 (Kaggle, dual T4, `STAGE=data ARGS="--source teacher --pilot"`):** 30 train + 10 holdout tasks per domain, simulator `qwen3-4b-trace-nf4`, English, seeds 37 then 41, stop at first acceptance per task. Acceptance = reward 1, DB actually changed, matches oracle target, no write-policy violation, unique hash, encodes within 4,096. Expected: `counts.json` with per-domain yield `y`, attempts, GPU-seconds per candidate, rejection reasons.
- [ ] **Step 6:** Sizing (decisions.md trims): stop and ask if any `y < 0.40`, or if the projection cannot reach **70** accepted training and 8 holdout per domain within the remaining 20 GPU-hour data budget. Plan up to `min(180, max(100, ceil(90 / y)))` training candidates and `min(40, max(20, ceil(8 / y)))` holdout candidates per domain, pilot included.
- [ ] **Step 7 (Kaggle, dual T4, `STAGE=data ARGS="--source teacher"`, as many saved sessions as needed, resuming from the ledger):** round-robin over domains and splits until each has 90 accepted train and 8 holdout, or ceilings/budget stop it. Recompute spend between sessions. Expected: 70–90 train + 8 holdout per domain in `out/data/teacher.jsonl`. Stop before fitting if a minimum fails.
- [ ] **Step 8:** Write `out/data/mixed.jsonl` (all teacher train rows + the 2,000 ToolACE train rows). Check: teacher-only and mixed share the same 210–270 teacher rows and zero holdout rows; no source/split intersections. Save the data outputs as private Kaggle dataset `smallagent-data` (version per batch). Download `counts.json` to `results/t5-data/`; fill `docs/dataset.md` (provenance, revisions, licences, filters, counts, yields by domain incl. failed attempts, narrow-template note). Commit, push.

### Task 6: Fit the two adapters (Colab or Kaggle, one T4)

**Files:**
- Modify: `smallagent/train.py`, `smallagent/cli.py`, `tests/test_core.py`, `tests/test_integrations.py`

**Interfaces:**
- Consumes: `encode_trace`, `out/data/{teacher,mixed,toolace}.jsonl`.
- Produces: `fit(arm: str, epochs: int, out_dir: Path, resume: bool) -> dict`; `out/adapters/<arm>/` (final adapter); `out/training.json` keyed by arm with `epochs, unique_rows, optimizer_steps, examples_seen, nonpadding_tokens_seen, supervised_tokens_seen` (zeros for `base`, `teacher`, `hosted`) and holdout validation losses for base and both adapters.

- [ ] **Step 1:** Failing tests: `test_epoch_exposure` (5 rows, batch 1, accumulation 4, 2 epochs → 10 examples in 4 optimizer steps; tokens exclude padding), `test_resume_complete_only` (a newer incomplete checkpoint dir beside a complete one → resume picks the complete one; no example lost or doubled). Run; expect FAIL. Implement; PASS; commit.
- [ ] **Step 2:** Implement `fit` with spec T6 hyperparameters verbatim: NF4, FP16, double quant, SDPA, gradient checkpointing, LoRA all-linear r16 α32 dropout 0.05 no bias, AdamW torch, lr 2e-4 cosine, warmup 4 steps, max grad norm 1, batch 1, accumulation 4, seed/data seed 101, keep the short last group, shuffle once per epoch, KV cache off, loss every 4 steps, atomic complete checkpoints every 12 steps (keep 2 newest + final), final step used for every arm. Frozen input hashes and epoch schedule are checked on resume.
- [ ] **Step 3 (Colab T4 or Kaggle single T4, `STAGE=train ARGS="--arm mixed --steps 12 --pilot"`):** 48 disposable synthetic 4,096-token examples; record median/p90 s/step for steps 3–12, wall time, peak VRAM under `qlora` in `out/pilot.json`; separate fixture: stop at step 8 with checkpoint at 4, resumed vs uninterrupted step/LR/order/loss within 1e-3. Expected: finite loss, peak VRAM < 14 GiB.
- [ ] **Step 4:** Epochs: with N = accepted teacher train rows, teacher-only steps = `epochs × ceil(N/4)`, mixed steps = `ceil((N+2000)/4)`. Projected hours = p90 × steps × 1.2. Use 3 teacher-only epochs if both fits fit the 12 GPU-hour training budget, else 2; if 2 does not fit, stop and ask. Record the choice in `docs/decisions.md`.
- [ ] **Step 5:** Run `train --arm teacher-only --epochs <3|2>` and `train --arm mixed --epochs 1` in parallel on the two platforms (one T4 each), `--resume` after any session restore. Mixed may span two saved sessions. Check planned step counts and exact visits per training ID.
- [ ] **Step 6:** Compute holdout validation loss for base and both adapters; write `out/training.json`. Save adapters as private Kaggle dataset `smallagent-adapters`. Download `training.json` to `results/t6-train/`, write `RUN.md`, commit, push.

### Task 7: Gemini access and simulator choice (him, then agent)

**Files:**
- Modify: `smallagent/cli.py` (`quota` command), `smallagent/models.py` (Gemini route)

**Interfaces:**
- Consumes: `project_quota`, `rollout`, `out/pilot.json`.
- Produces: `out/quota.json` with measured user turns, hosted agent calls, role token usage, wall time, limits, 6-task panel projections (decisions.md fixes the 6-task panel), chosen simulator and whether `hosted` runs.

- [ ] **Step 1 (him):** ask him to (a) confirm billing is off for the AI Studio project, (b) read RPM, input TPM and RPD for `gemini-3-flash-preview` at aistudio.google.com/rate-limit and send the numbers, (c) add `GEMINI_API_KEY` to Kaggle Secrets for `smallagent-stage`. If he declines: `quota --local-only`, simulator `qwen3-14b-nf4`, no hosted arm (open teacher is the reference).
- [ ] **Step 2 (Kaggle, `STAGE=quota ARGS="--rpm R --tpm T --rpd D"`):** two synthetic tool exchanges per Gemini role in en and de, then the T4 pilot tasks with Gemini simulating for base, teacher, hosted (18 episodes) and hosted with the local 14B simulator (6). Thought signatures preserved per call ID in each role's history (test `test_gemini_roundtrip` from Task 8 must pass first on fixtures).
- [ ] **Step 3:** Gemini is the simulator only if all planned requests fit within 14 days at USD 0 under the RPM/TPM/RPD pacing rule of spec "Training budget"; otherwise `qwen3-14b-nf4`, and `hosted` runs only if its own agent calls pass the same check. Also check the evaluation GPU projection (slowest pilot episode × episodes × provisioned T4s × 1.2) against the remaining evaluation budget (13 GPU-hours); if it does not fit, stop and ask. Download `out/quota.json` to `results/t7-quota/`, commit, push.

### Task 8: Matched bilingual evaluation and report (Kaggle + Pi)

**Files:**
- Modify: `smallagent/bench.py`, `smallagent/models.py`, `smallagent/report.py`, `smallagent/cli.py`, tests
- Create: `docs/review.md`, draft `README.md`

**Interfaces:**
- Consumes: everything above; `out/quota.json` for simulator and panel.
- Produces: `make_panel(tasks_by_domain: dict[str, list[Task]], size: int) -> dict`; `summarize(episodes: list[dict], panel: dict) -> list[dict]`; `paired_bootstrap(a: dict, b: dict, n: int = 2000, seed: int = 314159) -> tuple[float, float]`; `out/panel.json`, `out/runs/<simulator>/<arm>/<lang>/<domain>/<task-sha256>/<seed>.json`, `out/results.csv`, `out/results.svg`.

- [ ] **Step 1:** Failing tests: `test_localization_invariants` (German subclass only appends the exact sentence; serialized tasks and evaluator inputs identical across languages), `test_resume_trial_key` (a saved tuple is skipped; one transport failure retried once), `test_resume_ignores_tmp` (Review Focus 1), `test_cap_termination_counted` (Review Focus 2: `max_steps` episode → reward 0, in denominator, cap-hit count 1), `test_protocol_hash_mismatch` (Review Focus 3: resume with a different simulator ID raises naming `simulator`), `test_mixed_simulator_rejected`, `test_gemini_roundtrip` (raw assistant fields and a thought signature for call ID `c1` passed into the next request of the same role), `test_paired_bootstrap` (all-zero paired differences → CI `(0.0, 0.0)`). Run; FAIL. Implement; PASS; commit.
- [ ] **Step 2:** `make_panel`: per domain exclude the T4 pilot task ID, sort by SHA-256 of `31:<domain>:<task id>`, take the first **6** (decisions.md). Write and commit `out/panel.json` (copied to `results/panel.json`) with sizes, content hashes, language prompt, simulator ID and settings, arm revisions, caps and seeds **before** any panel score is seen.
- [ ] **Step 3 (Kaggle/Colab, one arm × language per saved batch):** `evaluate --arm <arm> --lang <en|de>` for arms `base teacher-only mixed teacher hosted` (omit unavailable hosted), seeds `17,29,43`, 54 episodes per arm/language. Atomic writes; verify protocol hash and simulator on start; shared throttler across both Gemini roles; check remaining quota before each episode; stop before nine wall hours. Single-T4 batches (Gemini simulator) may run on Colab; dual-T4 batches on Kaggle. Save shards as private Kaggle dataset `smallagent-runs` versions.
- [ ] **Step 4:** If Gemini fails as simulator mid-panel: pause, keep its shards under its ID, stop and ask before restarting the whole matched panel under `qwen3-14b-nf4`.
- [ ] **Step 5 (Pi):** download the run shards (JSON only), run `.venv/bin/python -m smallagent.cli report`. Expected: 54 episodes per complete arm/language; incomplete cells reported and excluded; every row joined to `results/t6-train/training.json` and carrying the simulator ID. Metrics per spec "Evaluation protocol": pass¹ and pass³ with n=3, domain values + equal-domain macro, task bootstrap within domain (2,000, seed 314159, empirical 2.5/97.5 with linear interpolation), paired German − English in percentage points, communication-only failures and the no-literal sensitivity view, policy violation rate, primary failure labels, latency p50/p95, cost per 1,000 (hosted at uncached standard rates; local at the illustrative USD 0.20/GPU-hour).
- [ ] **Step 6:** Audit five passing and five failing episodes per arm/language (lowest SHA-256 of `<domain>:<task id>:<seed>`), labels and message indices in `docs/review.md`; language-compromised flag at >20%.
- [ ] **Step 7:** Draft `README.md` per spec "README and demo" from `results/` only. **Stop and ask him to approve the wording** of what the project is and how applications may describe it (decisions.md). Commit, push.

### Task 9: Export base and mixed to GGUF (Kaggle CPU)

**Files:**
- Modify: `smallagent/train.py` (`merge(arm: str, output_dir: Path) -> None`), `smallagent/cli.py`

**Interfaces:**
- Consumes: `out/adapters/mixed/`, pinned base.
- Produces: `out/models/base.Q4_K_M.gguf`, `out/models/tuned.Q4_K_M.gguf`, manifest with all input and output SHA-256.

- [ ] **Step 1 (Kaggle CPU, `.export` env):** `merge --arm mixed --output out/merged` (fresh FP16 base, `merge_and_unload()`, save safetensors, config, tokenizer, chat template) and `merge --arm base --output out/base`. Clone llama.cpp `b13382`, extract the x64 CPU release binary to `vendor/llama-bin` (verify SHA-256 `71c79b3b7123e4be81fa3e3751309b64e9c758c710f29dc834ee70991f33d578`), convert to f16 GGUF and quantize `Q4_K_M` with 4 threads, for both.
- [ ] **Step 2:** Check both GGUFs load with Qwen3 chat metadata and the merged hash differs from base. Check 30 GiB free first; if short, one arm per session. Save GGUFs as private Kaggle dataset `smallagent-gguf`. If conversion fails: keep the HF adapter and stop the demo until the converter smoke passes.
- [ ] **Step 3 (him, approved download):** bring the two GGUFs (about 2.5 GB each, estimate) to the Pi under `out/models/`. Commit export tooling and manifest, push.

### Task 10: MCP demo, Pi measurements, Docker and CI (Pi)

**Files:**
- Create: `smallagent/mcp_server.py`, `smallagent/demo.py`, `Dockerfile`, `.github/workflows/ci.yml`, `deps/pi-amd64.lock`
- Modify: `tests/test_integrations.py` (local tool smoke), `README.md`

**Interfaces:**
- Produces: MCP tools `get_order(order_id: str) -> dict`, `cancel_order(order_id: str, reason: str, request_id: str) -> dict`, client-only `confirm_order(order_id: str, reason: str) -> dict` (never in the model's tool schema); fixture `DEMO-100` starts `pending`; FastAPI `/health` returns 200 after listing all three functions; CLI `demo --smoke` and `demo --base-url URL`; `out/pi.json`.

- [ ] **Step 1:** Failing tests: `test_mcp_fixture_lifecycle` (confirmed cancel `DEMO-100`, reason `ordered by mistake`, request `r1` → `pending`→`cancelled` once; same ID with changed payload fails; another order ID or invalid reason preserves state), `test_tool_requires_confirmation` (cancel without confirmation → error, state preserved), `test_demo_rejects_template_without_tools` (Review Focus 5). FAIL → implement with `FastMCP`, `ClientSession`, `stdio_client` → PASS. Commit.
- [ ] **Step 2:** `demo --smoke` against the fixture backend. Live: `llama-server -m out/models/tuned.Q4_K_M.gguf --alias smallagent --host 127.0.0.1 --port 8080 -c 4096 -t 4 -ngl 0 -np 1 --jinja --reasoning-format none`, `curl -fsS http://127.0.0.1:8080/health`, `demo --base-url http://127.0.0.1:8080/v1`; then the same for base. One model at a time.
- [ ] **Step 3:** `llama-bench -m <gguf> -p 512 -n 128 -t 4 -ngl 0 -r 5 -o json` for both; record prompt/generation throughput and peak RSS in `out/pi.json`. Publish demo conversation times only if three conversations per model each finish within 180 s and RSS < 6 GiB; else publish fixed-prompt throughput only (decisions.md: extended Pi demo is cut first).
- [ ] **Step 4:** Dockerfile from `python:3.13.5-slim-bookworm@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419`; `docker build -t smallagent:local .`; `docker run --rm --network none smallagent:local python -m smallagent.cli demo --smoke`. Expected: smoke passes.
- [ ] **Step 5:** CI on `ubuntu-24.04`, checkout `08c6903cd8c0fde910a37f88322edcfb5dd907a8`, setup-python `e797f83bcb11b83ae66e0230d6156d7c80228e7c`, Python 3.13.5: compile `deps/pi-amd64.lock` once (commit it), sync, offline unit tests, Docker smoke; no secrets, no weights. Push; `gh run list` shows green. Add Pi results to README. Commit, push.
- [ ] **Step 6:** If native tool parsing fails: check `/v1/chat/completions` for a round-trippable tool call with the exported template; if still blocked, keep the throughput result and report the demo as blocked. Never label the fixture backend a model run.

### Task 11: Demo recording and finish (him, then agent)

- [ ] **Step 1 (him):** review the README and Pi measurements; record 60–90 s terminal screencast (or transcript): the same fixture with base and mixed, a tool call, the returned state, the bilingual table. Secrets masked, hardware named.
- [ ] **Step 2 (agent):** commit the demo if < 10 MB; verify every README number traces to a file in `results/`; check the spec's definition of done item by item (`unittest` passes, `cli report` validates every result cell, demo and Docker smoke pass, hosted arm recorded as run or unavailable with reason); tag `v1.0`; push.
- [ ] **Step 3:** draft the `profile/me.md` project entry from `results/` only; show it to him and save only after approval. Final message: repo URL, headline result vs base and teacher, GPU-hours used per platform, what was cut, what is open.
