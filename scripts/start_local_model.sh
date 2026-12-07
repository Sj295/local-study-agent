#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_MODELS="$PWD/.local-runtime/models"
export OLLAMA_NO_CLOUD=1
exec .local-runtime/ollama serve
