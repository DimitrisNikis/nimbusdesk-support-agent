#!/usr/bin/env bash
set -euo pipefail

export AGENT_CONFIG="${1:?Pass the agent configuration}"
shift
export COMPOSE_PROJECT_NAME="nimbusdesk-load-$(date +%s)-$$"
export NIMBUSDESK_PORT=0 AGENT_PORT=0 JAEGER_UI_PORT=0
export NIMBUSDESK_TOKENS='{"load-alice":"alice"}'
export NIMBUSDESK_USER_TOKEN=load-alice
export COMPOSE_FILE="${COMPOSE_FILE:-compose.yaml}:tools/compose.load.yaml"
docker volume create nimbusdesk-project_model_cache > /dev/null
trap 'docker compose --profile "*" down --volumes' EXIT

make up seed
docker compose build rag agent
docker compose run --rm --no-deps -T rag python index_embeddings.py
docker compose up -d --wait jaeger agent
address=$(docker compose port agent 8010)
python3 -B tools/run_load.py --config "$AGENT_CONFIG" --port "${address##*:}" --levels "$@"
