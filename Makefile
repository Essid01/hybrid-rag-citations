.PHONY: install lint format test check eval eval-retrieval validate api ui up clean

install:
	python -m pip install -e ".[dev,ui]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest

check: lint test

eval:
	python -m hybrid_rag.evaluation run

eval-retrieval:
	python -m hybrid_rag.evaluation run --retrieval-only

validate:
	python -m hybrid_rag.evaluation validate

api:
	uvicorn hybrid_rag.api.app:create_app --factory --reload

ui:
	streamlit run ui/app.py

up:
	docker compose up --build

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache', '.cache')]"
