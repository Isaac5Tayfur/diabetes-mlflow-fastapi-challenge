sync:
	uv sync --locked --dev

train:
	uv run python -m training.train --data-path data/data2.csv

api:
	uv run python -m api.app

test:
	uv run pytest

lint:
	uv run ruff check .

typecheck:
	uv run mypy api training

check: lint typecheck test
