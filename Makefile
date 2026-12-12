MAKEFLAGS += --no-print-directory
.PHONY: up up-core health down clean seed test release-check eval load compare-models

CONFIG ?= baseline
SPLIT ?= eval
CASE ?=
CONCURRENCY ?= 1 4 8
MODEL_PROFILES ?= mini full

SEED_SQL = docker compose exec -T db psql -X -U postgres -d nimbusdesk -v ON_ERROR_STOP=1 --single-transaction -f /init-sql/seed.sql -f /init-sql/seed_knowledge.sql -f /init-sql/seed_agent.sql

up: up-core
	@initialized=$$(docker compose exec -T db psql -XAt -U postgres -d nimbusdesk -c "SELECT to_regclass('rag.documents') IS NOT NULL") || exit 1; \
	case "$$initialized" in t) ;; f) $(SEED_SQL) ;; *) echo "Unexpected database state" >&2; exit 1 ;; esac
	docker compose build rag
	docker compose run --rm --no-deps -T rag python index_embeddings.py
	docker compose up -d --build --wait jaeger agent

up-core:
	docker compose up -d --wait db
	docker compose exec -T db psql -X -U postgres -d nimbusdesk -v ON_ERROR_STOP=1 --single-transaction -f - < db/service_role.sql
	docker compose up -d --build --wait nimbusdesk

health:
	docker compose exec -T agent python - < tools/check_health.py

down:
	docker compose --profile "*" down

clean:
	@project=$$(docker compose config --format json | python3 -c "import json, sys; print(json.load(sys.stdin)['name'])") || exit 1; \
	if [ "$$project" != nimbusdesk-project ]; then echo "Refusing to clean project '$$project' (expected nimbusdesk-project)" >&2; exit 1; fi
	docker compose -f compose.yaml -p nimbusdesk-project --profile "*" down --volumes

seed:
	$(SEED_SQL)

test:
	python3 -B tests/test_load.py
	bash tests/test_seed.sh

release-check: export OPENAI_API_KEY :=
release-check: test
	HF_HUB_OFFLINE="$${HF_HUB_OFFLINE:-0}" bash tests/test_seed.sh --memory-update
	bash tests/test_seed.sh --memory-delete
	bash tests/test_seed.sh --memory-rebuild
	@echo "PASS: release checks completed"

eval:
	python3 -B tools/run_cases.py --run --split "$(SPLIT)" --config "$(CONFIG)" $(if $(strip $(CASE)),--case $(CASE),--all)

load:
	bash tools/load_stand.sh "$(CONFIG)" $(CONCURRENCY)

compare-models:
	mkdir -p reports/model-comparison
	docker compose run --build --rm --no-deps -T --user "$$(id -u):$$(id -g)" -e AGENT_CONFIG=policy-v2 \
		-v "$(CURDIR)/data:/fixtures:ro" -v "$(CURDIR)/reports/scenarios:/evidence:ro" \
		-v "$(CURDIR)/tests/check_org_policy.py:/app/check_org_policy.py:ro" \
		-v "$(CURDIR)/reports/model-comparison:/results" \
		rag python - --profiles $(MODEL_PROFILES) $(if $(filter 1,$(LIVE)),--live,) < tools/compare_policy_models.py
