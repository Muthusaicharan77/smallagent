# llama.cpp on the Pi (Task 1)

- Asset: `llama-b13382-bin-ubuntu-arm64.tar.gz` from the ggml-org/llama.cpp release `b13382`
- SHA-256 `e727af2ee3230fd0f9151ba1be4a147066f4af6a14b725e46fad58e412aa508d`: verified
- `llama-server --version` (with `LD_LIBRARY_PATH` set to the extracted folder):
  `version: 1.2.0-dev (build 13382, commit 6d44fea7e)`, built with GNU 14.2.0 for Linux aarch64
- Checked on 2026-12-16 on the Raspberry Pi 5 (see `platform.json`).
