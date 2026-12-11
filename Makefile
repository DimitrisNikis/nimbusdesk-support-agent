MAKEFLAGS += --no-print-directory
.PHONY: up health down seed test eval load eval-completeness

CONFIG ?= baseline
SPLIT ?= eval
CASE ?= eval-07
CONCURRENCY ?= 1 4 8

up:
	docker compose up -d --wait db
	docker compose exec -T db psql -X -U postgres -d nimbusdesk -v ON_ERROR_STOP=1 --single-transaction -f - < db/service_role.sql
	docker compose up -d --build --wait

health:
	docker compose exec -T db psql -U postgres -d nimbusdesk -c "SELECT 1 AS db_ok;"
	docker compose exec -T nimbusdesk python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8000/health', timeout=5).read().decode().strip())"

down:
	docker compose down

seed:
	docker compose exec -T db psql -X -U postgres -d nimbusdesk -v ON_ERROR_STOP=1 --single-transaction -f /init-sql/seed.sql -f /init-sql/seed_knowledge.sql -f /init-sql/seed_agent.sql

test:
	python3 -B tests/test_load.py
	bash tests/test_seed.sh

eval:
	python3 -B tools/run_cases.py --run --split "$(SPLIT)" --config "$(CONFIG)" --case $(CASE)

eval-completeness:
	mkdir -p reports/fixed-context
	docker compose run --build --rm --no-deps -T -e AGENT_CONFIG="$(CONFIG)" -e EXPERIMENT_COMMIT="$$(git rev-parse HEAD)" -v "$(CURDIR)/data:/fixtures:ro" -v "$(CURDIR)/tests/link_attribution.py:/app/link_attribution.py:ro" -v "$(CURDIR)/reports/fixed-context:/results" rag python - --live < tests/check_completeness.py

load:
	bash tools/load_stand.sh "$(CONFIG)" $(CONCURRENCY)
