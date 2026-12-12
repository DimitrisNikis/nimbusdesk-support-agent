#!/usr/bin/env bash
set -euo pipefail

work_dir=$(mktemp -d)
export UPDATE_CORPUS="$work_dir/knowledge.jsonl"
export COMPOSE_FILE="compose.yaml:tests/compose.corpus-update.yaml"
export COMPOSE_PROJECT_NAME="nimbusdesk-update-$(date +%s)-$$"
export NIMBUSDESK_PORT=0

cleanup() {
    docker compose down --volumes --rmi local
    rm -f "$UPDATE_CORPUS"
    rmdir "$work_dir"
}
trap cleanup EXIT

cp data/knowledge.jsonl "$UPDATE_CORPUS"

visible_upload_limit() {
    docker compose exec -T db psql -X -v ON_ERROR_STOP=1 \
        -U postgres -d nimbusdesk -Atc "
        SELECT r.version,
               substring(r.chunk_text FROM 'Team — ([0-9]+) МиБ')
        FROM rag.chunk_embeddings AS probe
        CROSS JOIN LATERAL rag.search_chunks(
            'alice', probe.embedding, probe.model_id, 2147483647
        ) AS r
        WHERE probe.document_id = 'upload_limits'
          AND probe.version = 2
          AND probe.chunk_id = 1
          AND r.document_id = 'upload_limits'
        ORDER BY r.version, r.chunk_id;
    "
}

make up-core seed
docker compose build rag
docker compose run --rm -T rag python index_embeddings.py

before=$(visible_upload_limit)
if [[ "$before" != "2|1024" ]]; then
    echo "FAIL: expected 2|1024 before update, got '$before'" >&2
    exit 1
fi
echo "PASS: before update Alice sees only upload_limits v2, Team limit 1024 MiB"

python3 - "$UPDATE_CORPUS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
docs = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

current = [
    doc for doc in docs
    if doc["document_id"] == "upload_limits" and doc["status"] == "current"
]
assert len(current) == 1 and current[0]["version"] == 2, current
v2 = current[0]

old_limit = "Team — 1024 МиБ"
assert v2["text"].count(old_limit) == 1, v2["text"]

v3 = {
    **v2,
    "version": 3,
    "text": v2["text"].replace(old_limit, "Team — 1536 МиБ"),
}
v2["status"] = "obsolete"
docs.append(v3)

with path.open("w", encoding="utf-8") as file:
    for doc in docs:
        print(json.dumps(doc, ensure_ascii=False), file=file)
PY

make seed
docker compose run --rm -T rag python index_embeddings.py

after=$(visible_upload_limit)
if [[ "$after" != "3|1536" ]]; then
    echo "FAIL: expected 3|1536 after update, got '$after'" >&2
    exit 1
fi
echo "PASS: after update Alice sees only upload_limits v3, Team limit 1536 MiB"
echo "PASS: the stored v2 vector cannot bring obsolete v2 back into search"

docker compose run --rm -T rag python search.py alice \
    "Можно ли на тарифе Team загрузить файл размером 1200 МиБ?"