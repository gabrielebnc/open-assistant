#!/bin/sh
set -eu

if ! command -v llama-server >/dev/null 2>&1; then
    echo "Install llama.cpp first: brew install llama.cpp" >&2
    exit 1
fi

exec llama-server -hf "${OPENASSISTANT_MODEL:-Qwen/Qwen3-4B-GGUF:Q4_K_M}" --host 127.0.0.1 --port 8642 -c 8192 -np 1 --reasoning off "$@"
