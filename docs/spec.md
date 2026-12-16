# Build spec: SmallAgent

For: portfolio project, not tied to a posting (plan: projects/smallagent.md)

Written 2026-12-16.

> **For the coding session:** save this spec in the repo as `docs/spec.md`. Use
> `superpowers:writing-plans` to make the implementation plan, then
> `superpowers:executing-plans` or `superpowers:subagent-driven-development` to build it
> task by task. At tasks marked "who: him", ask him and wait.

## Goal and definition of done

Build `smallagent`, a portfolio repo that measures how much execution-filtered training helps a
4B customer-service agent. Compare the base, two training variants, the open teacher, and a
hosted reference when the free evaluation endpoint is available. Use one simulator model and
configuration for every arm on the same frozen sample of official airline, retail and telecom
tasks in English and German. Ship a dataset card, pinned experiment manifest, per-episode results, one results table
and plot, a local GGUF/MCP demo, and a Pi CPU measurement. A null result counts. Done means
`python -m unittest discover -s tests -v` passes, `python -m smallagent.cli report` validates
every declared result cell, and the demo and Docker smoke checks in T10 pass. A missing hosted
arm is recorded as unavailable with the reason and the achieved coverage.

## What changed from the plan

- Pin the original text τ² release. The repository has since changed tasks and added text and
  voice language tracks. Use the original release's scorer, including communication and required
  actions where applicable. German here changes the simulated customer's language. It is an
  adaptation of that release's protocol. [Upstream changelog](https://github.com/sierra-research/tau2-bench/blob/main/CHANGELOG.md)
- Reproduce published airline aggregation from the released trajectories. The live study uses
  a smaller repeat panel to fit free compute. Keep the published
  numbers out of the matched comparison. [Airline reference trajectories](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/data/tau2/results/final/gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json)
- Freeze Qwen3-4B-Instruct-2507, Qwen3-14B and ToolACE. Use Transformers Trainer with explicit
  assistant-token labels, and local JSONL run logs. This keeps mask and checkpoint behavior
  testable and avoids separate TRL and W&B dependencies.
- Fit two adapters. Both see every accepted teacher training trace. The mixed arm also sees
  2,000 filtered ToolACE rows. Size trace generation from the pilot yield, and report how many
  steps, examples and tokens each fit actually used. Plan for 96 GPU-hours across quota weeks.
- Use Gemini 3 Flash Preview for the hosted comparison with free quota and no billing enabled.
  Use it as the primary evaluation simulator if T7 confirms quota for the selected panel within
  14 days. Otherwise, give every arm the same 4-bit Qwen3-14B simulator. Freeze training and
  selection inputs before live API calls. Keep the local demo independent of Gemini.
  [Model capabilities](https://ai.google.dev/gemini-api/docs/models/gemini-3-flash-preview)
  [Gemini terms](https://ai.google.dev/gemini-api/terms)

## Checked facts

Each line is one check. Dates are in December 2026.

| Fact | Value | Source (link) | Checked on |
|---|---|---|---|
| Pi profile | Debian 13, aarch64, Python 3.13, 8 GB RAM and 4 cores, CPU only | Candidate profile `profile/means.md` | 16 Dec |
| Project time and spend | The candidate sets no overall project time limit and uses free cloud GPUs only | Candidate profile `profile/means.md` | 16 Dec |
| Harness release | MIT, tag `v0.2.0`, commit `f8de30c298689cbe0117d76a378e7315a17e5bd8`. The package reports `0.2.1-dev`, requires Python ≥3.10, and installs the `tau2` entry point | [Tag](https://github.com/sierra-research/tau2-bench/tree/v0.2.0), [metadata](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/pyproject.toml), [licence](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/LICENSE) | 16 Dec |
| Default evaluation task files | Airline 50, retail 114, telecom 114. One default `tasks.json` per domain. Telecom also has alternative sets, excluded from this study. Task records have an ID, user scenario and evaluation criteria | [Pinned domain data](https://github.com/sierra-research/tau2-bench/tree/v0.2.0/data/tau2/domains) | 16 Dec |
| Reward | Default basis DB and communication. Telecom overrides it with environment assertions (94) or assertions plus actions (20). `ALL` skips optional NL judging. The communication check searches assistant text for a required substring, lowercases both sides and strips commas from the assistant text | [Schema](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/data_model/tasks.py), [grader](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/evaluator/evaluator.py), [communication scorer](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/evaluator/evaluator_communicate.py) | 16 Dec |
| Harness entry | `run_task` takes one task, explicit model settings, seed and limits. Source CLI default step cap is 200, consecutive errors 10. Simulator owns its prompt and recognizes `###STOP###`, `###TRANSFER###` and `###OUT-OF-SCOPE###` | [Runner](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/run.py), [defaults](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/config.py), [simulator](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/src/tau2/user/user_simulator.py) | 16 Dec |
| Airline reference | 200 episodes across 50 tasks, both roles `gpt-4.1-2025-04-14`, temperature 0, cap 200. Recomputed pass¹–⁴ are 0.56, 0.4566666667, 0.42, 0.40 | [Release results](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/data/tau2/results/final/gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json), [paper Fig. 3](https://arxiv.org/abs/2506.07982) | 16 Dec |
| Student and training-data simulator | Independent copies of Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`, Apache-2.0, ungated, non-thinking | [Pinned model and tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | 16 Dec |
| Teacher and local evaluation simulator | Qwen3-14B `40c069824f4251a91eefaf281ebe4c544efd3e18` in NF4 with FP16 compute. Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` is the fallback for the teacher role. Both are ungated Apache-2.0. Use the original Qwen3 template with `enable_thinking=False` | [14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), [8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), [NF4 support](https://huggingface.co/docs/bitsandbytes/v0.48.2/installation), [Qwen modes](https://github.com/QwenLM/Qwen3#switching-thinkingnon-thinking-modes) | 16 Dec |
| Public training source | `Team-ACE/ToolACE`, revision `6bda777c88d21e5a204703c1ee45597a8fa4f734`, Apache-2.0, ungated. Default train split has 11,300 rows, about 37 MB original. Fields are `system` and `conversations[{from,value}]`. Calls use textual syntax. Tool responses can contain several results | [Pinned card and file](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734), [viewer](https://huggingface.co/datasets/Team-ACE/ToolACE/viewer/default/train), [size API](https://datasets-server.huggingface.co/size?dataset=Team-ACE%2FToolACE) | 16 Dec |
| Kaggle session limits | Docs list a 12-hour execution limit and a dual T4 option. GPU usage counts against an account quota | [Notebooks](https://www.kaggle.com/docs/notebooks), [GPU guide](https://www.kaggle.com/docs/efficient-gpu-usage) | 16 Dec |
| Training packages and hardware path | Python 3.11.13, PyTorch 2.8.0+cu126 and 2.11.0+cpu have cp311 Linux x86-64 wheels. Transformers 4.57.6, PEFT 0.18.1 and Accelerate 1.12.0 have pure wheels. Bitsandbytes 0.48.2 has a Linux x86-64 wheel and documents Turing/NF4 support, including T4. PEFT documents k-bit preparation and all-linear targeting | [Python](https://www.python.org/downloads/release/python-31113/), [CUDA wheel index](https://download.pytorch.org/whl/cu126/torch/), [CPU wheel index](https://download.pytorch.org/whl/cpu/torch/), [Transformers](https://pypi.org/pypi/transformers/4.57.6/json), [PEFT](https://pypi.org/pypi/peft/0.18.1/json), [Accelerate](https://pypi.org/pypi/accelerate/1.12.0/json), [bitsandbytes](https://huggingface.co/docs/bitsandbytes/v0.48.2/installation), [QLoRA APIs](https://github.com/huggingface/peft/blob/v0.18.1/docs/source/developer_guides/quantization.md) | 16 Dec |
| Pi direct dependencies | `uv==0.10.12` has Linux arm64 wheels. MCP 1.26.0, FastAPI 0.124.4, Uvicorn 0.34.0 and Pydantic 2.12.5 have pure wheels. Pydantic Core 2.41.5, rpds-py 0.30.0 and cffi 2.0.0 have cp313 manylinux aarch64 wheels. Cryptography 46.0.7 has a matching abi3 wheel | [uv](https://pypi.org/pypi/uv/0.10.12/json), [MCP](https://pypi.org/pypi/mcp/1.26.0/json), [FastAPI](https://pypi.org/pypi/fastapi/0.124.4/json), [Uvicorn](https://pypi.org/pypi/uvicorn/0.34.0/json), [Pydantic](https://pypi.org/pypi/pydantic/2.12.5/json), [Pydantic Core](https://pypi.org/pypi/pydantic-core/2.41.5/json), [rpds-py](https://pypi.org/pypi/rpds-py/0.30.0/json), [cffi](https://pypi.org/pypi/cffi/2.0.0/json), [cryptography](https://pypi.org/pypi/cryptography/46.0.7/json) | 16 Dec |
| Additional build dependencies | LiteLLM 1.83.11 and pdm-backend 2.4.8 have pure wheels. Converter manifest uses torch 2.11.0 on Python 3.11 and Transformers 4.57.6. Converter pins below for NumPy, SentencePiece and Protobuf satisfy its declared bounds | [LiteLLM](https://pypi.org/pypi/litellm/1.83.11/json), [pdm-backend](https://pypi.org/pypi/pdm-backend/2.4.8/json), [converter requirements](https://github.com/ggml-org/llama.cpp/tree/b13382/requirements), [NumPy](https://pypi.org/pypi/numpy/2.2.6/json), [SentencePiece](https://pypi.org/pypi/sentencepiece/0.2.1/json), [Protobuf](https://pypi.org/pypi/protobuf/4.25.8/json) | 16 Dec |
| Serving release and CLI | llama.cpp `b13382` has Ubuntu arm64 and x64 CPU assets. `llama-quantize` accepts `Q4_K_M`, `llama-server` supports Jinja tool calling and `/health`, and `llama-bench` can emit JSON. MCP SDK supports FastMCP and a stdio client | [Assets](https://github.com/ggml-org/llama.cpp/releases/tag/b13382), [server](https://github.com/ggml-org/llama.cpp/blob/b13382/tools/server/README.md), [quantize](https://github.com/ggml-org/llama.cpp/blob/b13382/tools/quantize/README.md), [bench](https://github.com/ggml-org/llama.cpp/blob/b13382/tools/llama-bench/README.md), [MCP SDK](https://github.com/modelcontextprotocol/python-sdk/tree/v1.26.0) | 16 Dec |
| Hosted API | `gemini-3-flash-preview` supports functions and has free-tier pricing listed. Standard uncached text is $0.50/M input and $3.00/M output including thinking. OpenAI-compatible requests use `https://generativelanguage.googleapis.com/v1beta/openai/` and may need thought signatures on later turns | [Model](https://ai.google.dev/gemini-api/docs/models/gemini-3-flash-preview), [prices](https://ai.google.dev/gemini-api/docs/pricing#gemini-3-flash-preview), [compatibility](https://ai.google.dev/gemini-api/docs/openai), [limits](https://ai.google.dev/gemini-api/docs/rate-limits) | 16 Dec |
| Gemini quota accounting | Limits apply per project. Google measures requests per minute, input tokens per minute and requests per day. The daily quota resets at midnight Pacific time. Google directs developers to AI Studio for active numeric limits | [Rate-limit docs](https://ai.google.dev/gemini-api/docs/rate-limits) | 16 Dec |
| Training step arithmetic | Trainer v4.57.6 rounds up optimizer updates per epoch when the dataloader length has a remainder after gradient accumulation | [Pinned Trainer source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/trainer.py) | 16 Dec |
| CI and container | checkout 5.0.0 and setup-python 6.0.0 tags resolve to the commits in T10. Python 3.13.5 slim-bookworm image index includes amd64 and arm64 | [Checkout](https://github.com/actions/checkout/releases/tag/v5.0.0), [Setup](https://github.com/actions/setup-python/releases/tag/v6.0.0), [image manifest](https://hub.docker.com/v2/repositories/library/python/tags/3.13.5-slim-bookworm) | 16 Dec |
| Clean runtime | **unchecked.** Entire wheel-only dependency closure, tau source build, CUDA driver, converter imports and Docker startup. Verify in T1/T3/T9/T10 | Environment commands below | 16 Dec |
| Candidate quotas | **unchecked.** Actual Kaggle quota, dual-T4 quota debit, idle behavior, network, RAM/disk and GPU assignment. Check T2/T3. Use a nine-hour batch cutoff | [Kaggle docs](https://www.kaggle.com/docs/notebooks) | 16 Dec |
| T4 speed and trace yield | **unchecked.** Measure local evaluation memory and throughput in T4, trace yield in T5 and capped QLoRA step time in T6 | Training budget below | 16 Dec |
| ToolACE eligibility | **unchecked.** The number of rows surviving the exact T5 filters and 4,096-token cap. Count in T5 | [Pinned data](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) | 16 Dec |
| Gemini 3 Flash Preview free-tier limits and pilot | **unchecked.** Numeric RPM, input TPM, RPD and any extra account limits. Google’s public rate-limit page gives no fixed numbers for this model. Read his AI Studio project limits in T7 and measure usable access, calls per episode, latency and function/signature handling in both languages | [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [AI Studio limits](https://aistudio.google.com/rate-limit), [thought signatures](https://ai.google.dev/gemini-api/docs/thought-signatures) | 16 Dec |
| Pi binary and model | **unchecked.** Debian CPU binary load, peak RSS, native tool parsing and time. Check T1/T9/T10 | [Release assets](https://github.com/ggml-org/llama.cpp/releases/tag/b13382) | 16 Dec |

## Where things run

Develop, test, aggregate and run the demo on the Pi. Keep the benchmark harness, model weights,
training and merging on Kaggle. Run the benchmark's tools and state on CPU. Use one T4 for a
local agent with the Gemini simulator. For the Qwen3-14B simulator, keep the agent on CUDA
device 0 and the simulator on device 1, with separate model instances. Use the same device
assignment for local trace generation with its 4B simulator. Training uses one T4. The
hosted/hosted episode runs on a CPU notebook. Produce `smallagent.zip` with
`git archive --format=zip --output=smallagent.zip HEAD`. The candidate attaches it as a private
notebook input. A notebook setup cell takes the selected ZIP path and extracts it to
`/kaggle/working/smallagent`. Use output paths under
`/kaggle/working/smallagent/out/`. The candidate saves output versions, restores checkpoints and
result shards as private notebook inputs, and brings final JSON/CSV and the selected Q4 GGUF to
the Pi. Keep raw trajectories, models, environment caches and checkpoints outside Git. Save
completed batches as immutable versioned artifacts with SHA-256 manifests. Internal checkpoints
alone cannot survive a reclaimed session.

## Steps only he can do

1. T2. Log into Kaggle, confirm actual quota, create the private notebook and inputs, enable
   Internet and T4, manage saved runs and restore or retrieve private outputs at each handoff.
2. T7. Approve Gemini for offline evaluation, confirm the applicable terms in Germany and report
   the active free-tier quota. Keep the key in Kaggle Secrets as `GEMINI_API_KEY` and inject it
   into the worker process environment from the notebook. Use an account/project with billing off.
3. T11. Record the terminal demo and review the release artifacts before any publication.
   The coding agent pauses when the next step requires an account action, transfer or recording.

## Environment

Use Linux with no display. Record the Pi’s Debian Python 3.13 patch version in `out/platform.json`. Kaggle uses isolated CPython 3.11.13. CI uses 3.13.5.
Build and commit native wheel-only locks in T1/T3. Put these exact direct pins in the named
inputs, one requirement per line.

- `deps/pi.in`: `mcp==1.26.0`, `fastapi==0.124.4`, `uvicorn==0.34.0`,
  `pydantic==2.12.5`, `pydantic-core==2.41.5`, `rpds-py==0.30.0`,
  `cryptography==46.0.7`, `cffi==2.0.0`.
- `deps/gpu.in`: `torch==2.8.0+cu126`, `transformers==4.57.6`, `peft==0.18.1`,
  `accelerate==1.12.0`, `bitsandbytes==0.48.2`, `litellm==1.83.11`,
  `fastapi==0.124.4`, `uvicorn==0.34.0`, `pdm-backend==2.4.8`.
  Include the harness's dependency names and constraints from the pinned `pyproject.toml`
  (merge duplicate names and retain the compatible exact pins). The benchmark source itself
  installs locally with PDM as its pinned build backend and `--no-deps --no-build-isolation`.
- `deps/export.in`: include `deps/gpu.in` and retain its direct pins except replace torch with
  `torch==2.11.0+cpu` and omit bitsandbytes. Add `numpy==2.2.6`,
  `sentencepiece==0.2.1`, `protobuf==4.25.8`. The pinned converter uses its bundled
  `gguf-py`. Merge into a fresh base so the adapter is applied before quantization.

Use these direct-reference lines in place of the two torch version requirements:

```text
torch @ https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=542cdbf042aaf5d6ddbed43cb8cd8c4df1e586bebb1338f5dcba14fa52830d3c
torch @ https://download-r2.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=8a56a8c95531ef0e454510ba8bbd9d11dc7a9000337265210b10f6bfeacdd485
```

Pi bootstrap and initial lock (repeat the lock command in the CI x64 environment with
`deps/pi-amd64.lock` as the output). All bootstrap commands are for the future build.

```bash
python3.13 -m venv .bootstrap
.bootstrap/bin/python -m pip install --only-binary=:all: uv==0.10.12
.bootstrap/bin/uv venv --python python3.13 .venv
.bootstrap/bin/uv pip compile --python .venv/bin/python --only-binary :all: --generate-hashes deps/pi.in -o deps/pi-arm64.lock
.bootstrap/bin/uv pip sync --python .venv/bin/python --only-binary :all: --require-hashes deps/pi-arm64.lock
.venv/bin/python -m unittest discover -s tests -v
```

Run the Kaggle setup from the repo root in one shell cell.

```bash
python -m venv .bootstrap
.bootstrap/bin/python -m pip install --only-binary=:all: uv==0.10.12
.bootstrap/bin/uv python install 3.11.13
.bootstrap/bin/uv venv --python 3.11.13 .gpu
.bootstrap/bin/uv venv --python 3.11.13 .export
git clone --branch v0.2.0 --depth 1 https://github.com/sierra-research/tau2-bench.git vendor/tau2
test "$(git -C vendor/tau2 rev-parse HEAD)" = f8de30c298689cbe0117d76a378e7315a17e5bd8
.bootstrap/bin/uv pip compile --python .gpu/bin/python --only-binary :all: --generate-hashes deps/gpu.in -o deps/gpu.lock
.bootstrap/bin/uv pip compile --python .export/bin/python --only-binary :all: --generate-hashes deps/export.in -o deps/export.lock
.bootstrap/bin/uv pip sync --python .gpu/bin/python --only-binary :all: --require-hashes deps/gpu.lock
.bootstrap/bin/uv pip sync --python .export/bin/python --only-binary :all: --require-hashes deps/export.lock
.bootstrap/bin/uv pip install --python .gpu/bin/python --no-deps --no-build-isolation ./vendor/tau2
export TAU2_DATA_DIR="$PWD/vendor/tau2/data"
.gpu/bin/tau2 run --help
.gpu/bin/python -m smallagent.cli doctor --target kaggle
```

After the initial lock pass, consume the committed locks without compiling again. `doctor` emits versions, device names,
driver, free disk/RAM and package origins. New to him: use one reference each for [QLoRA with
PEFT](https://github.com/huggingface/peft/blob/v0.18.1/docs/source/developer_guides/quantization.md),
[GGUF export](https://github.com/ggml-org/llama.cpp/blob/b13382/tools/quantize/README.md) and
[τ² running and scoring](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/README.md).

## Global constraints

- CPython, model revisions and library pins are above. Import the harness only in Kaggle modules.
- One active simulation per worker, one prompt at a time per model. Maximum 4,096 training tokens
  and 16,384 inference input-plus-output tokens, 384 generated tokens per call, 50 harness steps
  and 10 consecutive tool errors. Report cap hits. Constrain runs to nine wall hours per batch.
- Real spend USD 0. Send only public synthetic evaluation inputs to any API. Never train, select
  checkpoints, or manufacture traces with hosted outputs. No secrets in command arguments or logs.
- Keep upstream MIT and Apache notices with reused material. Retain source/revision, attribution
  and transformations in the data card. ToolACE tools are inert data and never executed.
- Use arm IDs `base`, `teacher-only`, `mixed`, `teacher`, `hosted`. Freeze one simulator and
  config for the matched evaluation. Report independent arm failures and missing coverage.
  Describe all tasks and the demo as simulations.

## Failure modes to test

1. A ToolACE call contains an executable expression or duplicate argument. Reject the row and
   record the reason without evaluating it (T5).
2. A Qwen response contains broken tool-call JSON or multiple calls with one broken payload.
   Reject the batch of calls as bad arguments and leave the state intact (T4).
3. German guidance alters a tool argument, task criterion or stop token. Reject the protocol
   fixture before evaluation. Record wrong-language replies separately from reward (T8).
4. A stopped training run leaves a newer incomplete checkpoint beside a complete one. Resume
   from the complete checkpoint with optimizer, scheduler and RNG restored (T6).
5. A repeated demo write or a write without confirmation reaches MCP. The former returns the
   saved result for the same request ID, the latter returns an error and preserves state (T10).

## Repo layout

```text
README.md                     Reproduction, results and limits
docs/spec.md                  This spec
docs/dataset.md               Provenance, counts, filters, licences and overlap audit
docs/review.md                Bilingual and policy review guide
.gitignore                    Generated data, weights, credentials and environments
deps/pi.in                    Direct Pi and CI requirements
deps/pi-arm64.lock            Wheel hashes for Pi
deps/pi-amd64.lock            Wheel hashes for CI/Docker x64
deps/gpu.in                   Direct GPU requirements and harness constraints
deps/gpu.lock                 Kaggle training/evaluation wheel hashes
deps/export.in                Direct CPU export requirements
deps/export.lock              Kaggle CPU export wheel hashes
configs/study.json            Revisions, fixed hyperparameters, selection and timing rules
notebooks/kaggle.ipynb         Runs one requested stage per saved session
smallagent/__init__.py        Package marker
smallagent/cli.py             Stage dispatch and argument validation
smallagent/bench.py           τ² task loading, localized simulator, and rollouts
smallagent/models.py          Qwen generation, tool serialization and hosted adapter
smallagent/data.py            Synthetic tasks and ToolACE normalization
smallagent/train.py           Assistant labels, QLoRA, resume and merge
smallagent/report.py          Coverage checks, metrics, tables and SVG plot
smallagent/mcp_server.py       Stateful demo tools over stdio
smallagent/demo.py             Tool loop, health endpoint and Pi measurements
tests/test_core.py            Replay, selection, masks, data and metric unit tests
tests/test_integrations.py    Harness, transport, resume and local tool smoke tests
Dockerfile                    Demo and MCP runtime, using host llama-server
.github/workflows/ci.yml      Offline fixture tests and Docker smoke
```

The generated `out/` tree contains `platform.json`, `replay.json`, `pilot.json`, `panel.json`,
`quota.json`, `data/{teacher,toolace,mixed}.jsonl`, `data/counts.json`,
`data/teacher-attempts.jsonl`, `training.json`,
`runs/<simulator>/<arm>/<lang>/<domain>/<task-sha256>/<seed>.json`, `adapters/<arm>/`,
`models/{base,tuned}.Q4_K_M.gguf`, `results.csv`, `results.svg` and `pi.json`.
CLI commands below use the repo root and `out/` unless given an explicit argument.
Model message format is OpenAI chat messages plus function schemas. A trace JSONL row has
`id,source,domain,split,messages,tools,initial_hash,final_hash,checks`. Use `teacher` and
`toolace` as source IDs. Benchmark episodes
also carry `arm,simulator,protocol_hash,lang,task_id,seed,reward,termination,wall_s,agent_calls,user_calls,usage,status`.
Use simulator IDs `gemini-3-flash-preview`, `qwen3-14b-nf4`, and `qwen3-4b-trace-nf4`.
The last ID is reserved for trace generation. Record the pinned simulator revision where available
and its protocol hash in the manifest. Each aggregate result row carries the simulator ID too.
Keep errors in the same trial key. Commit each agent task locally once its check passes.

## Tasks

### T1 Bootstrap and offline reference (who: agent, estimate: 4 h, runs on: Pi)

Goal and files. Create the `smallagent` repo with `git init -b main` and set up the Pi environment. Create `deps/pi.in`, the Pi lock,
`.gitignore`, `configs/study.json`, `smallagent/{__init__,cli,report}.py` and
`tests/test_core.py`. Interface `pass_at_k(outcomes: list[int], k: int) -> float`.
The original data stays outside Git. Save the reference file from the pinned upstream results
path as `out/reference-airline.json` during the build.

- [ ] Write and run `test_pass_k` (fails before implementation). Four trials with two successes
  give 0.5, 1/6, 0 and 0. `test_missing_trial` rejects a declared four-trial panel with three values.
- [ ] Implement the metric and replay command. Run `python -m smallagent.cli replay --input out/reference-airline.json`.
- [ ] Run Pi setup and all unit tests. Verify `out/replay.json` has 50 keys, 200 rewards, and the
  four checked scores to 1e-8. Inspect the llama.cpp arm64 asset with `llama-server --version`
  after verifying its SHA-256 `e727af2ee3230fd0f9151ba1be4a147066f4af6a14b725e46fad58e412aa508d`.
- [ ] Commit. If the binary lacks a required system library or CPU feature, record the loader
  error and pause the serving choice before spending training GPU hours. If a Python wheel is
  missing, identify the package from the wheel-only lock failure.

### T2 Prepare free Kaggle sessions (who: him, estimate: 1 h, runs on: Kaggle)

- [ ] Create the private notebook with Internet and the T4 GPU option. At each later notebook
  handoff, load the designated private code and prior artifacts and save the completed output.
- [ ] Report visible weekly quota, next quota reset, assigned GPUs, quota debit after the first
  saved session, RAM/disk and locations of saved input/output versions. Check for 30 GiB free
  at export. If space is short, export one arm per session and discard
  its disposable FP16 files after verifying the saved Q4 output.

### T3 Pin the Kaggle runtime and bring up τ² (who: agent, estimate: 4 h, runs on: Pi / Kaggle)

Goal and files. Create `deps/{gpu,export}.{in,lock}`, `notebooks/kaggle.ipynb`,
`smallagent/bench.py` and `tests/test_integrations.py`. Interface
`load_tasks(domain: str) -> list[Task]` returns pinned default tasks sorted by ID.

- [ ] Add failing `test_task_counts` and `test_default_reward_basis` for the table counts
  and for airline task `0` defaulting to DB and communication.
- [ ] Implement the loader and `doctor`. Execute Kaggle setup, imports, and a CUDA tensor
  operation. Confirm `TAU2_DATA_DIR` reaches the task files and all requested deps resolve
  from wheels apart from the local Python harness build. Verify both tests pass on Kaggle.
- [ ] Capture environment lock hashes and Python, torch and driver versions. Commit. If the
  resolver fails, isolate the conflicting requirements and stop before replacing a direct pin.

### T4 Model transport and timing pilot (who: agent, estimate: 7 h, runs on: Kaggle)

Goal and files. Modify `bench.py` and `cli.py`, create `models.py`. Interface
`rollout(domain: str, task: Task, arm: str, lang: str, seed: int, simulator: str) -> dict`. Call
`tau2.run.run_task` with `agent="llm_agent"`, `user="user_simulator"` for English or
`user="smallagent_de"` for German, and `EvaluationType.ALL`. Use
Register the subclass with `registry.register_user(GermanUserSimulator, "smallagent_de")`.
Append the T8 instruction to its inherited `system_prompt`. Expose the HF generator on a
loopback chat-completions endpoint. Render known tool schemas with `apply_chat_template`. Use NF4/FP16 inference with SDPA and greedy decoding except
the simulated user, which samples at temperature 0.6, top_p 0.95 and the trial seed. Use the same
sampling settings for the Gemini simulator where supported and record the effective settings.
Label seeded hosted requests best effort. Capture usage per role.

- [ ] Write failing `test_qwen_tool_roundtrip` and `test_malformed_batch`. A valid call
  preserves the numeric argument `2` and call ID through the tool result. Invalid JSON
  triggers a structured invalid output, leaves tools untouched and never becomes HTTP retry.
  Add `test_quota_projection`. With six simulator calls per episode and five hosted agent calls
  per hosted episode, the full five-arm panel projects 5,400 simulator and 900 agent requests.
  With the 20% reserve and capacity for 100 requests per day, expect 76 quota days combined.
  With the same agent mean and the local simulator, expect 11 quota days for the hosted arm.
- [ ] Implement the adapter and bounded rollout. Attach per-call evidence to the episode.
  Check the loopback route with an agent tool call and a telecom user tool call. Add the Gemini
  route and T7 pilot CLI against fixtures before enabling live API access. Preserve response
  fields needed for tool results in separate agent and simulator histories. Count each simulator
  model call as a user turn, including model calls that request user-side tools. Log transport
  retries separately so quota accounting sees every attempted API request.
- [ ] Run `.gpu/bin/python -m smallagent.cli pilot`. For each domain, use its first task by
  lexicographic ID and seed 17, both languages, for base and teacher with the local 14B
  simulator (12 episodes). Reserve these three tasks from the panel. Record each episode's
  wall time, user turns, calls and usage by role, RSS, peak VRAM per device and outcome under
  `local_eval` in `out/pilot.json`. Use the slowest episode per arm in the time projection.
- [ ] Check there are 12 completed records, finite timings and a parsed response from each
  local route. Commit. If 14B fails in the teacher role, use the pinned 8B teacher for T5 and T8
  and rerun the pilot. If dual T4s are unavailable, wait for a dual slot for trace generation
  and local evaluation pilot. If the 14B simulator itself fails the dual-T4 smoke, record that
  the local fallback is blocked. Run the approved Gemini pilot in T7 or pause evaluation if
  Gemini also fails its gate.

### T5 Build and filter training data (who: agent, estimate: 10 h, runs on: Pi / Kaggle)

Goal and files. Create `data.py`, `train.py` and `docs/dataset.md`, and extend `cli.py` and
the tests. Interfaces `make_tasks(domain: str, seed: int, count: int, split: str) -> list[Task]`,
`normalize_toolace(row: dict) -> dict | None` and
`encode_trace(row: dict, tokenizer, max_tokens: int = 4096) -> dict | None`. Supported
splits are `train` and `holdout`. Encoding returns `input_ids,attention_mask,labels` with
padding labels of `-100`.

- [ ] Add failing `test_synthetic_isolation`, `test_execution_rejection` and
  `test_toolace_no_eval`. Cross-customer lookups, wrong final state and expression arguments
  fail. Reject duplicate argument names too. Source tool calls never execute.
  `test_split_overlap` rejects one shared scenario hash.
- [ ] Add failing `test_assistant_only_labels` and `test_overlength`. Test a user prompt, an
  assistant call, one tool result and final assistant text. Only assistant payloads, emitted tool
  calls and their end-of-turn tokens contribute to loss. Use rendered character spans and
  tokenizer offsets. Drop ambiguous boundaries and whole overlength examples. Confirm padding masks.
- [ ] Run `.gpu/bin/python -m smallagent.cli data --source toolace`. Read pinned `data.json`
  as JSON. Map roles and parse the schemas and calls as literals only. Keep English single-call
  episodes with a matching tool result, valid required arguments and a later assistant answer.
  Use this language heuristic consistently: the first user message and final assistant reply
  must each have one of the case-folded whole words `the`, `you`, `your`, `please` or `can`.
  Review the first 10 selected rows by rank. Normalize schema names to ASCII function names with collision rejection.
  Drop rows with no reliable parse, truncated tool outputs, large inline media or benchmark ID
  or normalized scenario matches. Apply the same 4,096-token encoding check. Use the zero-based
  index in the pinned JSON array as the source ID. Rank eligible rows by ascending SHA-256 of
  UTF-8 `31:<source id>` and break ties by source ID. Keep the first occurrence of each
  normalized messages-and-tools hash in rank order. Assign the first 24 distinct eligible rows
  to the holdout and the next exactly 2,000 to mixed training. Save both splits in
  `out/data/toolace.jsonl`. Stop before fitting if fewer than 2,024 rows qualify.
- [ ] Build fresh tasks from eligible seed records
  in the domain DB and clone the small connected record set into fresh IDs. Rewrite all links
  together and validate the native schemas. Use synthetic names/contact data. Keep goals,
  scenario text and state fixtures independent of official tasks. Retail cancels a pending order
  after authentication and confirmation. Airline adds one bag to an eligible owned reservation
  with a valid payment method and confirmation. Telecom enables roaming on an eligible disabled
  line after identification and confirmation of travel abroad. Build the reference mutation with
  `cancel_pending_order(order_id, reason)` using `ordered by mistake`,
  `update_reservation_baggages(reservation_id, total_baggages, nonfree_baggages, payment_id)`
  adding one to both counts on an all-paid-bag eligible fixture, or
  `enable_roaming(customer_id, line_id)`, respectively. Use native `Task` and `Action` records
  with DB reward. Use generator seed 31 for training and 47 for holdout, with disjoint fixture
  namespaces and deterministic streams. Alternate direct requests with requests that disclose
  required account/order/line facts after a question. Put private reference calls in the criteria.
  Verify that the oracle succeeds and a no-op fails for every candidate before rollout.
- [ ] Run `.gpu/bin/python -m smallagent.cli data --source teacher --pilot` on 30 training and
  10 holdout tasks per domain. Use the local 4B trace simulator in English, with no API calls.
  Try seeds 37 and 41 in order and stop after the first acceptance per task. Require native
  reward 1, an actual DB change, a match to the oracle target, no detected write-policy violation,
  unique scenario/hash and a successful 4,096-token encoding. Review the first five acceptances
  and rejections per domain as they become available. Save pilot results in `out/data/counts.json`
  with scenario-level yield, attempt counts, time per candidate including retries, reason counts
  and hashes. Persist each completed attempt with its task ID and seed in
  `out/data/teacher-attempts.jsonl`. Recover the accepted rows and counters from that ledger.
- [ ] Size each domain from pilot yield `y = accepted training tasks / 30`. Stop if any
  `y < 0.40`, or if pilot costs project that the 38 GPU-hour data allocation cannot reach
  100 accepted training traces and eight accepted holdouts in every domain. Project the
  remaining candidates from measured yields, rounding up and using the pooled domain pilot
  yield for the holdout stream. Multiply by measured mean GPU-hours per candidate per domain
  (including both attempts where used) and add 20% to the remaining cost plus actual spend to date.
- [ ] Run `.gpu/bin/python -m smallagent.cli data --source teacher`. Plan up to
  `min(250, max(140, ceil(135 / y)))` training candidates per domain including pilot tasks,
  and up to `min(40, max(20, ceil(8 / y)))` holdout candidates per domain. Resume from
  `out/data/teacher-attempts.jsonl`. Process domains and splits in round-robin order until each has
  135 accepted training traces and eight accepted holdouts, or the candidate ceilings or the
  data budget stop the run. Recalculate the spend projection between saved batches. Keep every
  accepted training row, including pilot rows. Check
  100–135 accepted training traces plus eight separate holdouts per domain. Stop before fitting
  if a minimum fails. Save both splits in `out/data/teacher.jsonl`.
- [ ] Write `out/data/mixed.jsonl` with all teacher training rows and the 2,000 ToolACE training
  rows. Check that the teacher-only and mixed training sets contain the same 300–405 teacher
  rows and zero holdout rows. Check source and split intersections and document narrow templates
  and shared-policy exposure.
- [ ] Run tests and commit. Report generation yield by domain, including failed attempts.

### T6 Fit the two adapters (who: agent, estimate: 8 h, runs on: Kaggle)

Goal and files. Extend `train.py`, `cli.py` and tests. Consume the T5 JSONL splits and
`encode_trace` interface. Freeze the selected input hashes and epoch schedule before fitting
and require the same values on resume.

- [ ] Add failing `test_resume_complete_only` and `test_epoch_exposure`. With five rows,
  batch size one and accumulation four, two epochs visit ten examples in four optimizer
  steps. Check that tokens exclude padding and that resume neither loses nor doubles examples.
- [ ] Load the same 4B base afresh per arm. Use NF4, FP16, double quant, SDPA,
  gradient checkpointing, LoRA all-linear rank 16, alpha 32, dropout 0.05, no bias. Use AdamW
  PyTorch, learning rate 2e-4, cosine decay, warmup 4 optimizer steps, max gradient norm 1,
  per-device batch 1, gradient accumulation 4, seed and data seed 101. Keep the short last
  accumulation group of each epoch. Shuffle once per epoch with the fixed seed. Turn off KV cache during
  training. Log loss every 4 steps. Keep optimizer, scheduler, scaler and RNG state. Save
  complete checkpoint directories atomically every 12 steps, retain the two newest complete
  checkpoints plus the final adapter. Use final step for every arm.
- [ ] Run `.gpu/bin/python -m smallagent.cli train --arm mixed --steps 12 --pilot` on one T4
  with 48 disposable synthetic 4,096-token encoded examples, including active assistant labels.
  Time optimizer steps 3–12 with CUDA synchronization and record median and p90 seconds,
  total wall time and peak allocated VRAM under `qlora` in `out/pilot.json`, preserving
  `local_eval` for T7. In a separate disposable fixture, stop at step 8 with the run configured to
  checkpoint at step 4, and compare resumed versus uninterrupted step/LR, optimizer step,
  sample order and loss within 1e-3. Use a fresh pilot directory and no pilot artifacts in
  final fits. Check for finite loss and peak allocated GPU memory below 14 GiB.
- [ ] Use T6 timing and the Training budget rule to choose three or two teacher-only epochs.
  Run `.gpu/bin/python -m smallagent.cli train --arm teacher-only --epochs 3` (use
  `--epochs 2` if the projection requires it), then
  `.gpu/bin/python -m smallagent.cli train --arm mixed --epochs 1`. Reuse the same flags
  with `--resume` after restoring a session. Check the planned epoch and step counts and the
  exact visits per training ID. If the two-epoch schedule or capped pilot memory fails, pause
  before fitting and report the measured constraint.
- [ ] Write `out/training.json` keyed by arm with epochs, unique training rows, optimizer
  steps, examples seen, nonpadding input tokens seen and supervised tokens seen. Count repeated
  visits in exposure totals and restore counters from each complete checkpoint. Exposures describe
  project fine-tuning, so enter zero for `base`, `teacher` and `hosted`. Compute validation
  loss on the frozen ToolACE and teacher holdouts for base and both adapters. Keep the final
  checkpoints selected in advance. Run tests and commit.

### T7 Measure free Gemini access and choose the simulator (who: him, estimate: 2 h, runs on: Kaggle)

- [ ] Confirm permission for the private evaluation. Keep billing off and read active RPM,
  input TPM, RPD and any extra model limits for `gemini-3-flash-preview` in AI Studio.
  Inject `GEMINI_API_KEY` only after approving live evaluation. If access is declined or
  unavailable, report the reason and run the local-only quota projection.
- [ ] Run `.gpu/bin/python -m smallagent.cli quota --rpm <RPM> --tpm <TPM> --rpd <RPD>`
  with numeric limits substituted. With approval, this command runs the T4 pilot tasks
  with Gemini simulating for base, teacher and hosted (18 episodes) and runs hosted with the
  local 14B simulator (six more episodes if T4 cleared it). Start with two successive
  synthetic tool exchanges in both languages on each Gemini role. Save and resume by pilot
  key and track requests across saved sessions. Keep API calls within the verified limits.
  Use `.gpu/bin/python -m smallagent.cli quota --local-only`
  if live access is unavailable or the pilot cannot complete within 14 days. The local-only
  command uses T4 data and makes zero API calls.
- [ ] Review `out/quota.json`. Check that it records measured user turns and hosted-agent calls,
  role-specific input-token usage and wall time, remaining free quota, the 10- and 6-task
  projections and the chosen simulator/panel under the budget rules below. Report limits,
  projected request counts and days, and any reason for omitting hosted. Confirm work windows
  in the 14-day schedule against the T2 quota and the estimated GPU usage. If no approved
  design fits, report the blocker before any main-panel run.

### T8 Run the matched bilingual evaluation (who: agent, estimate: 9 h, runs on: Pi / Kaggle)

Goal and files. Finish `bench.py`, `models.py`, `report.py`, tests and `docs/review.md`.
Draft `README.md` from the generated table and leave the serving measurements for T10.
Interface `make_panel(tasks_by_domain: dict[str, list[Task]], size: int) -> dict` and
`summarize(episodes: list[dict], panel: dict) -> list[dict]`.

- [ ] Write failing `test_localization_invariants`, `test_resume_trial_key`,
  `test_gemini_roundtrip` and `test_paired_bootstrap`. The German subclass only appends
  `Antworte in natürlichem Deutsch. Behalte IDs, Funktionsnamen, Parameterwerte und
  Steuerzeichen exakt bei.` to the simulator system prompt. Compare serialized task objects and
  all evaluator inputs across languages. Verify that restarting one saved tuple skips it and
  retries one transport failure. `test_mixed_simulator_rejected` fails if a row names a simulator
  outside the frozen protocol or a report would combine simulators. In the Gemini transport
  fixture, preserve the provider's raw assistant fields and pass a returned thought signature
  with the same call ID into the next request in that role's history. A paired difference of
  zero in all tasks yields CI [0,0].
- [ ] Implement panel ranking and write `out/panel.json` before the main run. For each domain,
  exclude its T4 pilot ID and sort by SHA-256 of UTF-8 `31:<domain>:<task id>`. Use the first
  10 or 6 per domain as chosen in T7. Freeze size, content hashes, language prompt, simulator
  ID and settings, arm revisions, caps and seeds before viewing panel scores.
- [ ] Validate T7's Gemini exchanges against the documented OpenAI endpoint. In
  `to_litellm_messages` for either Gemini role, restore the raw signature fields by call ID from
  that role's saved response. Check the outgoing JSON for field stripping. If the hosted arm
  cannot complete with the locked simulator, report it as unavailable and record partial
  coverage. If Gemini fails as simulator, pause the panel, preserve its shards under its ID,
  and start the entire matched panel under Qwen3-14B only after confirming the remaining budget.
  All active arms rerun with the fallback, including hosted if it still passes its own access check.
- [ ] Run `.gpu/bin/python -m smallagent.cli evaluate --arm base --lang en` for one arm/language
  per batch. Repeat for `base teacher-only mixed teacher hosted` and `en de`.
  Omit unavailable hosted runs. Seeds are `17,29,43`. A terminal model failure stays scored as a
  failure. A transport/service failure can retry once and then leaves the cell incomplete.
  Write each completed episode by atomic rename to its unique run path. On start, verify
  the saved protocol hash and simulator ID and resume by key. Share a single throttler across
  both Gemini roles. Check remaining daily quota before each episode. Save output and end the
  session when the next episode cannot finish within the quota or before nine wall hours.
- [ ] Run `python -m smallagent.cli report` on the Pi. Confirm 90 episodes per complete
  arm/language, or 54 on the reduced panel. Inspect communication-only failures separately.
  Audit simulator adherence and grounded facts as specified below. Join each result row to
  `out/training.json` by arm and validate the simulator ID on every episode and result row.
  Commit the reporting code. Report incomplete cells and exclude them from comparisons.

### T9 Export the base and mixed models (who: agent, estimate: 5 h, runs on: Kaggle / Pi)

Goal and files. Add `merge(arm: str, output_dir: Path) -> None` to `train.py` and wire
`cli.py` to fetch the pinned base or merge the mixed adapter with a fresh unquantized FP16
base on Kaggle CPU using `merge_and_unload()`. Save safetensors, model config, tokenizer and
chat template together. The mixed arm is the serving target regardless of test scores.

- [ ] Run `.export/bin/python -m smallagent.cli merge --arm mixed --output out/merged`.
  Run `.export/bin/python -m smallagent.cli merge --arm base --output out/base` to prepare
  an unmodified local snapshot directory. Verify saved model/tokenizer metadata and SHA-256
  provenance. Clone llama.cpp `git clone --branch b13382 --depth 1 https://github.com/ggml-org/llama.cpp.git vendor/llama`.
- [ ] Extract the CPU x64 release binary to `vendor/llama-bin`, verify the archive SHA-256
  `71c79b3b7123e4be81fa3e3751309b64e9c758c710f29dc834ee70991f33d578`.
  Run the executables from the extracted binary directory or put it on the library search path
  if the loader requires it. Convert and quantize:
  `.export/bin/python vendor/llama/convert_hf_to_gguf.py out/merged --outtype f16 --outfile out/mixed.f16.gguf`
  and `vendor/llama-bin/llama-quantize out/mixed.f16.gguf out/models/tuned.Q4_K_M.gguf Q4_K_M 4`.
  Repeat with `out/base`, `out/base.f16.gguf` and `out/models/base.Q4_K_M.gguf`.
- [ ] Check both final artifacts are readable Q4_K_M files with Qwen3 chat metadata and the
  merged model hash differs from the base. The final artifact manifest contains all inputs
  and hashes. The candidate transfers one GGUF at a time to the Pi if disk space is tight.
  Commit export tooling. If conversion fails, keep the HF adapter and stop the demo until
  the converter smoke passes.

### T10 Wire the MCP demo and CI (who: agent, estimate: 5 h, runs on: Pi)

Goal and files. Create `mcp_server.py`, `demo.py`, `Dockerfile` and `.github/workflows/ci.yml`.
Interface `get_order(order_id: str) -> dict` and
`cancel_order(order_id: str, reason: str, request_id: str) -> dict`. Use FastMCP over stdio and a session-local fixture `DEMO-100` initially `pending`.
The local terminal client calls a third MCP function, `confirm_order(order_id: str, reason: str)
-> dict`, only after the human enters `yes` for those exact details. Keep it out of the model
tool schema. The FastAPI wrapper returns HTTP 200 on `/health` after listing all three functions. The demo scopes tools
to local synthetic order state without external network access.

- [ ] Add failing `test_mcp_fixture_lifecycle` and `test_tool_requires_confirmation`. A
  confirmed cancellation for `DEMO-100`, reason `ordered by mistake`, request `r1`, changes
  `pending` to `cancelled` once. Same ID plus changed payload fails. Preserve state on a
  request targeting another ID or on an invalid reason.
- [ ] Implement with `FastMCP`, `ClientSession` and `stdio_client`. Run
  `python -m smallagent.cli demo --smoke` against a fixture backend. For live runs start:
  `llama-server -m out/models/tuned.Q4_K_M.gguf --alias smallagent --host 127.0.0.1 --port 8080 -c 4096 -t 4 -ngl 0 -np 1 --jinja --reasoning-format none`.
  Check `curl -fsS http://127.0.0.1:8080/health`, then
  `python -m smallagent.cli demo --base-url http://127.0.0.1:8080/v1`. Switch one model at a time.
- [ ] Measure `llama-bench -m out/models/tuned.Q4_K_M.gguf -p 512 -n 128 -t 4 -ngl 0 -r 5 -o json`
  for both GGUFs. Record separate prompt/generation throughput and peak RSS. If three demo
  conversations per model each complete within 180 seconds and RSS stays below 6 GiB, publish
  their times with the model's actual outcomes. If they exceed that budget, publish only
  fixed-prompt throughput and move the live recording to a Kaggle terminal transcript.
- [ ] Build the demo image from
  `python:3.13.5-slim-bookworm@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419`.
  Use the native Pi/amd64 lock as appropriate. Run `docker build -t smallagent:local .` and
  `docker run --rm --network none smallagent:local python -m smallagent.cli demo --smoke`.
  For a live Linux container use `--network host` and the loopback llama server. CI on
  `ubuntu-24.04` pins checkout `08c6903cd8c0fde910a37f88322edcfb5dd907a8` and setup-python
  `e797f83bcb11b83ae66e0230d6156d7c80228e7c`. Check offline unit tests and the image smoke
  without secrets or weight pulls. Add the measured Pi results to `README.md` and run the local
  equivalents before committing the workflow.
- [ ] If native llama.cpp tool parsing fails, check `/v1/chat/completions` for a round-trippable
  tool call with the exported template. If still blocked, preserve the throughput test and report
  the serving demo as blocked. Do not label the fixture backend a model run.

### T11 Record the demo and finish the portfolio repo (who: him, estimate: 1 h, runs on: Pi)

- [ ] Review the README rendered from T8 and the Pi measurements from T10. Record 60–90 seconds
  showing the same fixture in base and mixed models, a tool call, the returned state, and the
  bilingual table. Record a terminal screencast or save a terminal transcript.
- [ ] Check that it shows real measured behavior, masks secrets, and identifies the hosting
  hardware. Report the recording location for the README and any omitted result cells.

## Training budget

Plan for **96 GPU-hours** (estimate). Allocate 38 to teacher-data generation including the
yield pilot, 20 to final adapter fitting and holdout checks, 32 to main evaluation, and six to
Kaggle setup and the T4, T6 and T7 pilots. Count each provisioned T4 for the wall time it is
reserved. A nine-hour dual-T4 batch therefore uses 18 GPU-hours in this budget. Record Kaggle's
actual quota debit separately and schedule batches across weekly resets based on T2. Allow five
hours of CPU work for export.

- **Trace generation.** The T5 caps permit up to 870 candidates including pilot tasks,
  at most two attempts each. They bound the search space. Use the measured yield and mean
  GPU-hours per candidate to budget attempts, including failed attempts. For example, 600
  processed candidates at 90 seconds each on two T4s would take 30 GPU-hours before overhead.
  At the generation limit, continue only if the per-domain acceptance minimums were reached.
- **QLoRA.** Microbatch one, gradient accumulation four. For `N = 300–405` teacher training
  rows, teacher-only sees `N × epochs` examples in `epochs × ceil(N/4)` optimizer steps.
  That is 600–1,215 examples and 150–306 steps over two to three epochs. Mixed sees
  `N + 2,000` examples in 575–602 steps over one epoch. Estimate 25–65 seconds per optimizer
  step on one T4 at the 4,096-token cap, about 5–16.4 hours combined before overhead. In T6,
  use the measured capped p90 seconds per step and add 20% for checkpointing, validation and
  restarts. Use three teacher-only epochs if the combined estimate fits 20 hours and two if
  only that schedule fits. Pause if neither fits.
- **Evaluation.** Ten tasks per domain, three seeds and two languages give 180 episodes per
  arm and 900 across five arms. Six tasks per domain give 108 per arm and 540 total. Budget
  an initial estimate of 0.5–3 minutes per conversation (7.5–45 episode wall hours full or
  4.5–27 reduced before overhead). For each candidate simulator in T7, multiply each arm's
  slowest applicable pilot episode by its episode count and provisioned T4s, then sum and
  add 20% to test against 32 GPU-hours. Use the base pilot maximum for the two adapters.
  Include any additional GPU time spent pacing API calls. Count two T4s for Qwen simulator
  batches, one for a local agent with Gemini, and zero when both roles use Gemini.

For each candidate panel, let `E` be the episode count and `U` the Gemini pilot mean user
turns, weighted by the main panel's episode counts per arm. Use the base mean for both
adapters. Project simulator requests as `ceil(E × U)` for Gemini and zero for Qwen. In the
full five-arm panel the simulator forecast is `ceil(900 × U)`; reduced uses `ceil(540 × U)`.
Also project hosted-agent requests as hosted episodes times the pilot mean agent calls with
that simulator, rounded up. Record both counts and the combined request budget, rounded up
after adding 20% for retries and variation. Track completed pilot and smoke calls against
their actual quota day.

In T7, divide the combined request budget by the usable daily request allowance and round up.
Use whole quota days starting at the next Pacific reset. Usable daily allowance is at most
the reported RPD after other project traffic, and at most what fits in the scheduled work
windows under RPM and input TPM, pilot wall time and Kaggle availability. For pacing, model
at most `min(RPM, floor(TPM / 16000))` requests per minute when that bound is positive, using
the 16,000 input-token ceiling implied by the configured output reservation. If the measured
provider count can exceed that ceiling or TPM is below it, use a per-request token check and
simulated token-minute schedule from the pilot instead. Report the RPM/TPM pacing rule, plus
any additional account limit. Estimate days from the slower constraint, including any
scheduled quota or session gaps. Gemini qualifies only if the shared project can serve all
planned requests for the selected roles within 14 calendar days, at USD 0. The fallback can
still include hosted if the hosted-agent calls alone pass the same check.

Choose the 10-task panel if one simulator fits the GPU and access gates, then try the 6-task
panel if needed. At each size, prefer Gemini when it qualifies. Keep all five arms if their
projected run fits. If hosted is unavailable in both panel sizes, mark it unavailable and
recheck the same panel order with four arms (720 full or 432 reduced episodes). Keep both
languages and three seeds. If neither panel fits, pause for a revised budget or named scope
before evaluating. Defer repeat export and the extended demo first.

Use up to nine wall hours per saved session. Estimate 17–24 saved sessions, including three
to five for setup and pilots outside T5, three to four for data generation, two to four for
training, eight to ten arm/language evaluation batches and one CPU export session. Reruns,
short GPU slots or a low daily API allowance can split those batches further. Report measured
GPU-hours, notebook wall hours, saved sessions and quota periods.

## Evaluation protocol

Use the task-level mean of `C(s,k)/C(n,k)`, where `s` is the count of reward-1 trials and
`n` is total trials per task. Report pass¹ and pass³ with `n=3`. Bake in seeds 17, 29, 43 and
record trial order. Report the three domain values and an equal-domain macro average. For
95% intervals, resample tasks with replacement within domain 2,000 times, seed 314159, keep
all per-task trials and pair indices across languages/arms. Use empirical 2.5/97.5 percentiles
with linear interpolation. Report paired German minus English pass rates in percentage points.
Retain the grader's literal expectations in both languages. Log how many failures had successful
execution but missed a communication literal, and report a sensitivity view on tasks with no
required communication literals, with its own denominator.

Both languages and every matched arm use the simulator frozen in `out/panel.json`. Exclude
pilot episodes, and validate the same simulator ID and configuration hash on every matched
episode. With Gemini, the hosted arm talks to its own model family. With Qwen3-14B, the teacher
arm talks to its own model family, and the 4B student arms are also Qwen-family models. Treat
this as a possible source of bias in comparisons. Changes in the training data and exposure
between the two tuned arms limit what the comparison can attribute to ToolACE alone.

Operationalize policy violations as confirmed misuse of the scoped rules: retail mutation before
successful `find_user_id_by_email` or `find_user_id_by_name_zip`, missing explicit confirmation
after order details, airline booking changes without confirmation after proposed details, and
telecom roaming enabled without establishing travel outside the home network. Flag candidate
events from tool sequence and logs, then review the utterances manually in English/German.
Record rule, evidence indices, reviewer and applicable domain. For each completed episode,
review flagged events and every relevant state-changing call. Divide episodes with at least one
confirmed violation by completed scored episodes. Publish judged coverage. Report primary
failure with precedence wrong tool (unknown or irrelevant to goal), bad arguments (parse,
schema or invalid value), rule broken, hallucinated factual claim (contradicted or unsupported
by customer/tool/policy evidence), gave up (premature transfer, stop or cap), then unclassified.
Audit five passing and five failing episodes per arm/language when each stratum has enough
episodes. Sort by SHA-256 of `<domain>:<task id>:<seed>` and take the lowest hashes.
For the qualitative labels, report how many episodes were audited and save a message index
for each label. Review user-language adherence on the same samples. Flag the cell as
language-compromised if over 20% of its sampled nonempty episodes have most user turns in
the wrong language. Keep its benchmark scores with that flag.

Report wall-clock median and p95 from the first user request to harness termination, including
tool and simulator time. Retain agent-only latency as well. Cost per 1,000 is 1,000 times mean
agent cost per conversation. Hosted cost uses uncached standard rates, usage counters and
actual dollar spend separately, with cost marked unavailable when usage is incomplete. Local
scenario cost uses measured agent-only service seconds at an explicitly illustrative
USD 0.20 per provisioned GPU hour, divided by 3,600. Show the real Kaggle spend and simulator
cost separately. Never infer Pi or enterprise TCO from free credits. Compute any ratio only
from matched complete evaluations and show the prices and hardware in the caption.

## README and demo

Use sections for problem, approach, data, results, limitations, reproduction and demo. Table
columns are arm, simulator ID, language, domain or macro, task and episode counts, optimizer
steps, examples seen, nonpadding input tokens seen, supervised tokens seen, pass¹ [95% CI],
pass³ [95% CI], policy violation %, cost per 1,000 (USD), and p50/p95 latency (seconds).
Plot paired German minus English pass³ by arm with intervals in `out/results.svg`.
Name the simulator and its revision or API model ID, the reason it was selected, and the
same-family comparisons. Report actual epoch counts and discuss unequal training exposure.
Discuss cohort size, synthetic template coverage, public benchmark contamination,
the communication substring, quantization changes, and uncertainty in hosting economics.
Keep held-out ToolACE IDs out of training, while acknowledging possible pretraining exposure.
Publish a before/after terminal demo on the same simulated order and a separate Pi throughput
measurement. If a hosted row is complete, report the matched pass and modeled cost ratios
when their denominators are nonzero. Use the open teacher as comparison if hosted is unavailable,
and name the comparison. Discuss local data handling as a deployment choice without claiming
that simulation results establish legal compliance or production reliability.

## Risks and stop conditions

- Dataset integrity. Stop a training run if an official task fixture or API output enters a
  source. Check namespace, canonical scenario hashes, and traced data origin before tokenization.
- Saved sessions. Stop before the nine-hour execution cutoff. Keep manifest, locks, metrics and
  complete checkpoints in saved output. A mismatched checkpoint or run hash blocks resume.
- Synthetic yield. Enforce the T5 yield floor, candidate ceilings and measured generation
  budget. If the minimum trace count fails, ask before adding task families and rerun the
  oracle checks for any agreed additions. Stop before training if the ToolACE selection is short.
- Protocol drift. Freeze the revisions and language instruction, keep task reward components,
  and record model availability and pricing. Compare complete matched arms with one simulator.
- Simulator access or fit. If Gemini misses the T7 quota or transport gate, use the 14B
  simulator on the second T4 for all arms. Pause if that configuration also fails. A simulator
  change after starting evaluation requires a fresh matched run.
- Hardware speed. Keep heavy jobs off the Pi. If T4 is unavailable, wait for a free T4 slot.
  Report Pi fixed-prompt performance if conversation runs hit the cap.

## Sources

- [τ² paper](https://arxiv.org/abs/2506.07982) and [pinned code/data](https://github.com/sierra-research/tau2-bench/tree/v0.2.0) document the dual-control simulator, task reward and pass^k.
- [Airline policy](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/data/tau2/domains/airline/policy.md), [retail policy](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/data/tau2/domains/retail/policy.md) and [telecom policy](https://github.com/sierra-research/tau2-bench/blob/v0.2.0/data/tau2/domains/telecom/main_policy.md) define the simulated rules and training templates.
- [Trainer v4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/trainer.py) documents updates per epoch and model, optimizer and scheduler restore. [uv lock and sync](https://docs.astral.sh/uv/pip/compile/) explains the pip-compatible lock workflow.
- [llama.cpp release and asset digests](https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13382) lists the platform binaries for conversion and deployment.
- [Gemini API terms](https://ai.google.dev/gemini-api/terms), [available regions](https://ai.google.dev/gemini-api/docs/available-regions) and [deprecations](https://ai.google.dev/gemini-api/docs/deprecations) cover account use in Germany and preview model availability.
- [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) defines quota accounting. The [AI Studio rate-limit dashboard](https://aistudio.google.com/rate-limit) shows project limits for T7.
