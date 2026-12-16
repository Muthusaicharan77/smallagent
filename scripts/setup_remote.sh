#!/usr/bin/env bash
# Remote (Kaggle or Colab) setup, run from the repo root: source scripts/setup_remote.sh
# Builds the pinned environments from committed wheel locks (compiles them only if missing),
# installs tau2-bench v0.2.0 from source, and exports SMALLAGENT_OUT and TAU2_DATA_DIR.
set -euo pipefail

if [ -d /kaggle/working ]; then
  export SMALLAGENT_PLATFORM=kaggle SMALLAGENT_OUT=${SMALLAGENT_OUT:-/kaggle/working/out}
elif [ -d /content ]; then
  export SMALLAGENT_PLATFORM=colab SMALLAGENT_OUT=${SMALLAGENT_OUT:-/content/out}
else
  echo "unknown platform: neither /kaggle/working nor /content exists" >&2
  return 1 2>/dev/null || exit 1
fi
mkdir -p "$SMALLAGENT_OUT"

# Kaggle's Python has no ensurepip, so no venv for the bootstrap: install uv into a target folder.
UV=.bootstrap/lib/bin/uv
if [ ! -x "$UV" ]; then
  python -m pip install -q --only-binary=:all: --target .bootstrap/lib uv==0.10.12
fi
test -x "$UV"
"$UV" python install -q 3.11.13
[ -x .gpu/bin/python ] || "$UV" venv -q --python 3.11.13 .gpu
[ -x .export/bin/python ] || "$UV" venv -q --python 3.11.13 .export

if [ ! -d vendor/tau2 ]; then
  git clone -q --branch v0.2.0 --depth 1 https://github.com/sierra-research/tau2-bench.git vendor/tau2
fi
test "$(git -C vendor/tau2 rev-parse HEAD)" = f8de30c298689cbe0117d76a378e7315a17e5bd8

for env in gpu export; do
  if [ ! -f "deps/$env.lock" ]; then
    "$UV" pip compile -q --python ".$env/bin/python" --only-binary :all: \
      --generate-hashes "deps/$env.in" -o "deps/$env.lock"
  fi
  "$UV" pip sync -q --python ".$env/bin/python" --only-binary :all: \
    --require-hashes "deps/$env.lock"
done
"$UV" pip install -q --python .gpu/bin/python --no-deps --no-build-isolation ./vendor/tau2
export TAU2_DATA_DIR="$PWD/vendor/tau2/data"
.gpu/bin/tau2 run --help > /dev/null
echo "setup ok: $SMALLAGENT_PLATFORM, out=$SMALLAGENT_OUT"
