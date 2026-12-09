#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME="nimbusdesk-seedcheck-$(date +%s)-$$"
export NIMBUSDESK_PORT=0
export NIMBUSDESK_TOKENS='{"test-alice":"alice","test-boris":"boris","test-olga":"olga"}'

trap 'docker compose down --volumes' EXIT

db_sql() {
    docker compose exec -T db psql -X -v ON_ERROR_STOP=1 \
        -U postgres -d nimbusdesk "$@"
}

make up
make seed
docker compose exec -T nimbusdesk python - < tests/check_account.py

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
make up
make seed

actual=$(db_sql -Atc "
    SELECT count(*),
           count(*) FILTER (
               WHERE ticket_id = 'T-SEED-CHECK'
                 AND description = 'Created after seed'
           )
    FROM nimbus.tickets;
")

if [[ "$actual" != "4|1" ]]; then
    echo "FAIL: expected 4|1, got '$actual'" >&2
    exit 1
fi

echo "PASS: seed preserved all 4 tickets, including T-SEED-CHECK"