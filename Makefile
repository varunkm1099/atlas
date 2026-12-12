.PHONY: infra seed ingest api web eval eval-ablations eval-e2e test lint up smoke down

infra:            ## start Qdrant + Postgres
	docker compose up -d qdrant postgres
seed:             ## generate the demo corpus
	cd backend && uv run python ../scripts/seed_corpus.py
ingest:           ## incremental sync of data/corpus
	cd backend && uv run python -m atlas.ingestion.worker --sync
api:
	cd backend && uv run uvicorn atlas.main:app --reload --port 8000
web:
	cd frontend && npm run dev
eval:             ## retrieval eval + CI quality gate (no LLM needed)
	cd backend && uv run python -m atlas.evals.run --suite retrieval --gate ../evals/thresholds.json
eval-ablations:
	cd backend && uv run python -m atlas.evals.run --suite retrieval --ablations
eval-e2e:         ## needs LLM_API_KEY
	cd backend && uv run python -m atlas.evals.run --suite e2e
test:
	cd backend && uv run pytest -q
lint:
	cd backend && uv run ruff check atlas tests
up:               ## full stack in Docker
	docker compose up -d --build
smoke:            ## end-to-end check of the running stack
	python scripts/smoke_test.py
down:
	docker compose down
