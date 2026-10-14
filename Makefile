.PHONY: install demo test lint serve mcp eval up down
install:
	pip install -e ".[dev]"
demo:
	kp demo
test:
	pytest -q
lint:
	ruff check src tests
serve:
	kp serve --port 8000
mcp:
	kp mcp
eval:
	kp eval demo --min-auto-precision 0.95 --min-table-recall 0.9 --output eval-report.json
up:
	docker compose up -d --build && docker compose run --rm pipeline
down:
	docker compose down
