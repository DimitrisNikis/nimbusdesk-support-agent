MAKEFLAGS += --no-print-directory
.PHONY: up health down seed test eval load compare-models

CONFIG ?= baseline
SPLIT ?= eval
CASE ?= eval-07
CONCURRENCY ?= 1 4 8
MODEL_PROFILES ?= mini full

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

load:
	bash tools/load_stand.sh "$(CONFIG)" $(CONCURRENCY)

compare-models:
	mkdir -p reports/model-comparison
	docker compose run --build --rm --no-deps -T --user "$$(id -u):$$(id -g)" -e AGENT_CONFIG=policy-v2 \
		-v "$(CURDIR)/data:/fixtures:ro" -v "$(CURDIR)/reports/scenarios:/evidence:ro" \
		-v "$(CURDIR)/tests/check_org_policy.py:/app/check_org_policy.py:ro" \
		-v "$(CURDIR)/reports/model-comparison:/results" \
		rag python - --profiles $(MODEL_PROFILES) $(if $(filter 1,$(LIVE)),--live,) < tools/compare_policy_models.py
