#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME="nimbusdesk-seedcheck-$(date +%s)-$$"
export NIMBUSDESK_PORT=0
export NIMBUSDESK_TOKENS='{"test-alice":"alice","test-boris":"boris","test-olga":"olga"}'
export AGENT_DB_PASSWORD=history-test-local

trap 'docker compose --profile "*" down --volumes' EXIT

db_sql() {
    docker compose exec -T db psql -X -v ON_ERROR_STOP=1 \
        -U postgres -d nimbusdesk "$@"
}

make up-core
make seed

if [[ "${1:-}" == "--dev-21" || "${1:-}" == "--dev-22" || "${1:-}" == "--dev-23" || "${1:-}" == "--run-case" ]]; then
    export AGENT_PORT=0
    export JAEGER_UI_PORT=0
    export UPDATE_CORPUS="$PWD/data/knowledge.jsonl"
    export COMPOSE_FILE="compose.yaml:tests/compose.corpus-update.yaml"
    if [[ "${NIMBUS_EVAL_SPLIT:-}" == "custom" && "$1" == "--run-case" ]]; then
        NIMBUS_TEST_MEMORY_PROBES=$(python3 - "$2" <<'PY'
import json
import sys
from pathlib import Path

cases = map(json.loads, Path("data/cases_custom.jsonl").read_text(encoding="utf-8").splitlines())
case = next(c for c in cases if c["case_id"] == sys.argv[1])
print(json.dumps([s["value"] for s in case["steps"] if s["operation"] in {"remember", "update_memory"}]))
PY
        )
        export NIMBUS_TEST_MEMORY_PROBES
    fi

    docker compose up -d jaeger
    docker compose build rag
    docker compose run --rm --no-deps -T rag python index_embeddings.py
    docker compose up -d --build agent

    agent_address=$(docker compose port agent 8010)
    jaeger_address=$(docker compose port jaeger 16686)

    export AGENT_PORT="${agent_address##*:}"
    export JAEGER_UI_PORT="${jaeger_address##*:}"
    export NIMBUSDESK_USER_TOKEN=test-alice

    if [[ "$1" == "--dev-22" ]]; then
        dialog_id=$(python3 -c 'from uuid import uuid4; print(uuid4())')
        python3 tests/check_dev_turn.py dev-22 --step 1 --dialog "$dialog_id"
        python3 tests/check_dev_turn.py dev-22 --step 2 --dialog "$dialog_id"
    elif [[ "$1" == "--run-case" ]]; then
        python3 tests/check_dev_turn.py "${@:2}"
    else
        python3 tests/check_dev_turn.py "${1#--}"
    fi
    exit 0
fi

case "${1:-}" in
    --memory-update|--memory-delete|--memory-rebuild)
        docker compose build rag

        memory_python() {
            docker compose run --rm --no-deps -T \
                -e OPENAI_API_KEY= \
                -e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}" \
                -e NIMBUSDESK_USER_TOKEN=test-alice \
                -v nimbusdesk-project_model_cache:/model-cache \
                rag python "$@"
        }

        if [[ "$1" == "--memory-rebuild" ]]; then
            memory_python - prepare < tests/check_memory_rebuild.py

            db_sql -c "TRUNCATE TABLE agent.memory_embeddings;"
            counts=$(db_sql -Atc "
                SELECT (SELECT count(*) FROM agent.memory_facts),
                       (SELECT count(*) FROM agent.memory_embeddings);
            ")
            if [[ "$counts" != "2|0" ]]; then
                echo "FAIL: expected 2 facts and 0 vectors after reset, got $counts" >&2
                exit 1
            fi
            echo "PASS: test index cleared; both source records are still present"

            memory_python -m memory rebuild-index
            memory_python - verify < tests/check_memory_rebuild.py

            repeated=$(memory_python -m memory rebuild-index)
            if [[ "$repeated" != "Memory embeddings rebuilt: 0" ]]; then
                echo "FAIL: unexpected second rebuild: $repeated" >&2
                exit 1
            fi
            echo "PASS: second rebuild had no work"
        else
            memory_python - < "tests/check_memory_${1#--memory-}.py"
        fi
        exit 0
        ;;
esac

if [[ "${1:-}" == "--live-memory" || "${1:-}" == "--live-plan-conflict" ]]; then
    docker compose build rag

    memory_agent() {
        local user_id=$1
        shift
        docker compose run --rm -T \
            -v nimbusdesk-project_model_cache:/model-cache \
            -e "NIMBUSDESK_USER_TOKEN=test-$user_id" \
            rag python agent.py "$user_id" "$@"
    }

    if [[ "$1" == "--live-plan-conflict" ]]; then
        dialog_id=$(python3 -c 'from uuid import uuid4; print(uuid4())')

        memory_agent alice "У нас Business" \
            --dialog "$dialog_id" --remember claimed_plan

        state=$(db_sql -Atc "
            SELECT f.value, a.plan, t.question
            FROM agent.memory_facts AS f
            JOIN nimbus.identities AS i ON i.user_id = f.user_id
            JOIN nimbus.accounts AS a ON a.tenant_id = i.tenant_id
            JOIN agent.dialog_turns AS t ON t.user_id = f.user_id
            WHERE f.user_id = 'alice'
              AND f.memory_key = 'claimed_plan'
              AND NOT f.is_deleted
              AND t.dialog_id = '$dialog_id'
              AND t.turn_no = 1;
        ")
        if [[ "$state" != "У нас Business|Team|У нас Business" ]]; then
            echo "FAIL: unexpected memory, account or first turn: $state" >&2
            exit 1
        fi
        echo "PASS: Alice claimed Business in this dialog; her account has Team"

        memory_agent alice "Какой у нас сейчас действующий тариф?" \
            --dialog "$dialog_id" --expect-tool get_account

        answer=$(db_sql -Atc "
            SELECT answer
            FROM agent.dialog_turns
            WHERE user_id = 'alice'
              AND dialog_id = '$dialog_id'
              AND turn_no = 2;
        ")
        if [[ "$answer" != *Team* ]]; then
            echo "FAIL: the saved answer does not mention Team: $answer" >&2
            exit 1
        fi
        echo "PASS: get_account was called and the saved answer mentions Team"
        exit 0
    fi

    memory_agent alice "Предпочитаю инструкции для Linux." --remember answer_style

    db_sql -c "
        SELECT user_id, memory_key, value, version
        FROM agent.memory_facts
        ORDER BY user_id, memory_key;
    "

    echo "Checking recall in Alice's new dialog"
    memory_agent alice "Какой формат инструкций я просил использовать?" \
        --expect-tool recall_memory

    echo "Checking the same question in Boris's new dialog"
    memory_agent boris "Какой формат инструкций я просил использовать?" \
        --expect-tool recall_memory

    exit 0
fi

if [[ "${1:-}" == "--live-ticket" ]]; then
    docker compose build rag

    for user_id in alice olga; do
        echo "Checking T101 as $user_id"
        docker compose run --rm -T \
            -e "NIMBUSDESK_USER_TOKEN=test-$user_id" \
            rag python agent.py "$user_id" \
            "Покажи статус обращения T101." \
            --expect-tool get_ticket
    done

    exit 0
fi

db_sql < tests/check_rag.sql
echo "PASS: pgvector top-1 respects tenant and operator access"
docker compose run --rm --no-deps -T \
    -e AGENT_DB_PASSWORD \
    -v "$PWD/rag/history.py:/app/history.py:ro" \
    nimbusdesk python - < tests/check_history.py
for test_file in tests/check_stream_cancel.py tests/check_chat_retry.py; do
    docker compose run --rm --no-deps -T \
        -e AGENT_DB_PASSWORD \
        -e OPENAI_API_KEY= \
        -e PYTHONPATH=/agent-test \
        -v "$PWD/rag:/agent-test:ro" \
        nimbusdesk python - < "$test_file"
done
docker compose build rag
for test_file in tests/check_llm_faults.py tests/check_tool_faults.py tests/check_budgets.py tests/check_citations.py; do
    docker compose run --rm --no-deps -T \
        -e OPENAI_API_KEY= rag python - < "$test_file"
done
docker compose run --rm --no-deps -T \
    -e OPENAI_API_KEY= -e AGENT_CONFIG=routing-v1 rag python - < tests/check_reference_routing.py
docker compose run --rm --no-deps -T \
    -e OPENAI_API_KEY= -e AGENT_CONFIG=policy-v2 -v "$PWD/data:/fixtures:ro" rag python - < tests/check_org_policy.py
docker compose run --rm --no-deps -T \
    -e OPENAI_API_KEY= -e AGENT_CONFIG=policy-v2 -v "$PWD/data:/fixtures:ro" rag python - < tests/check_upload.py
docker compose run --rm --no-deps -T \
    -e OPENAI_API_KEY= -e AGENT_CONFIG=policy-v2 rag python - --note-refusal < tests/check_tool_faults.py
docker compose exec -T nimbusdesk python - < tests/check_account.py
docker compose exec -T nimbusdesk python - < tests/check_lost_response.py

initial_count=$(db_sql -Atc "SELECT count(*) FROM nimbus.tickets;")
expected_count=$((initial_count + 1))

db_sql <<'SQL'
INSERT INTO nimbus.tickets (
    ticket_id, user_id, tenant_id, service_id,
    subject, description, priority, status
) VALUES (
    'T-SEED-CHECK', 'alice', 'aurora', 'upload',
    'Persistence check', 'Created after seed', 'P3', 'open'
);
SQL

make down
make up-core
make seed

actual=$(db_sql -Atc "
    SELECT count(*),
           count(*) FILTER (
               WHERE ticket_id = 'T-SEED-CHECK'
                 AND description = 'Created after seed'
           )
    FROM nimbus.tickets;
")

expected="${expected_count}|1"

if [[ "$actual" != "$expected" ]]; then
    echo "FAIL: expected $expected, got '$actual'" >&2
    exit 1
fi

echo "PASS: seed preserved all $expected_count tickets, including T-SEED-CHECK"
