#!/usr/bin/env bash
# Build the pinned vLLM environment. Run from the repo root after scripts/setup_remote.sh.
set -euo pipefail
UV=.bootstrap/lib/bin/uv
[ -x .vllm/bin/python ] || "$UV" venv -q --python 3.11.13 .vllm
"$UV" pip sync -q --python .vllm/bin/python --only-binary :all: --require-hashes deps/vllm.lock
.vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
