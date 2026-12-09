MAKEFLAGS += --no-print-directory
.PHONY: up health down seed test

up:
	docker compose up -d --wait

health:
	docker compose exec -T db psql -U postgres -d nimbusdesk -c "SELECT 1 AS db_ok;"

down:
	docker compose down

seed:
	docker compose exec -T db psql -U postgres -d nimbusdesk -v ON_ERROR_STOP=1 --single-transaction -f - < db/seed.sql

test:
	bash tests/test_seed.sh