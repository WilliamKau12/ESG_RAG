.PHONY: help install install-dev install-eval sync clean lint format typecheck test test-cov \
        smoke-test ollama-pull docker-pull-model api ui docker-up docker-down docker-build \
        docker-logs precommit ingest index reindex ask benchmark benchmark-ragas save-dataset \
        download-samples

PYTHON := python3
UV     := uv
APP    := src

# ---------------- Aide ----------------
help: ## Afficher cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ---------------- Installation ----------------
install: ## Installer les dépendances de production via uv
	$(UV) sync

install-dev: ## Installer les dépendances de dev via uv
	$(UV) sync --extra dev

install-eval: ## Installer les dépendances d'évaluation (RAGAS)
	$(UV) sync --extra dev --extra eval

sync: install-dev ## Alias de install-dev

# ---------------- Qualité de code ----------------
lint: ## Lancer ruff
	$(UV) run ruff check $(APP) tests

format: ## Formater le code (ruff + black)
	$(UV) run ruff check --fix $(APP) tests
	$(UV) run black $(APP) tests

typecheck: ## Vérifier les types (mypy strict)
	$(UV) run mypy $(APP)

precommit: ## Installer et lancer pre-commit
	$(UV) run pre-commit install
	$(UV) run pre-commit run --all-files

# ---------------- Tests ----------------
test: ## Lancer les tests
	$(UV) run pytest

test-cov: ## Lancer les tests avec rapport de couverture HTML
	$(UV) run pytest --cov-report=html

smoke-test: ## Suite complète : ruff + mypy + pytest (validation rapide)
	@echo "[1/3] Linting (ruff)…"
	-$(UV) run ruff check $(APP) tests
	@echo "[2/3] Type-checking (mypy)…"
	-$(UV) run mypy $(APP)
	@echo "[3/3] Tests (pytest)…"
	$(UV) run pytest -q

# ---------------- Modèles locaux ----------------
ollama-pull: ## Télécharger le modèle LLM local par défaut
	@command -v ollama >/dev/null || (echo "Ollama n'est pas installé. https://ollama.com/download" && exit 1)
	ollama pull mistral:7b-instruct

# ---------------- Pipeline ----------------
download-samples: ## Télécharger des rapports publics dans data/raw/ (voir scripts/samples.json)
	$(UV) run python scripts/download_samples.py

ingest: ## Lancer l'ingestion des PDFs présents dans data/raw/
	$(UV) run python -m src.ingestion.pipeline

index: ## Indexer les chunks JSONL dans ChromaDB + BM25
	$(UV) run python -m src.retrieval.index

reindex: ## Réindexer (purge complète + reconstruction)
	$(UV) run python -m src.retrieval.index --reset

ask: ## Poser une question (usage: make ask Q="ma question")
	@if [ -z "$$Q" ]; then echo "Usage: make ask Q=\"votre question\""; exit 1; fi
	$(UV) run python -m src.generation.ask "$$Q"

benchmark: ## Jouer le dataset Q/R par défaut contre l'index local
	$(UV) run python scripts/run_benchmark.py

benchmark-ragas: ## Benchmark avec en plus les métriques RAGAS (lent, nécessite Ollama)
	$(UV) run python scripts/run_benchmark.py --ragas

save-dataset: ## Exporter le dataset sample dans data/eval/ pour pouvoir l'éditer
	$(UV) run python scripts/run_benchmark.py --save-sample-dataset

# ---------------- Services ----------------
api: ## Lancer l'API FastAPI en local
	$(UV) run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

ui: ## Lancer l'interface Streamlit
	$(UV) run streamlit run src/ui/app.py

# ---------------- Docker ----------------
docker-build: ## Build de l'image Docker
	docker compose build

docker-up: ## Démarrer toute la stack (Ollama + API + UI)
	docker compose up -d

docker-down: ## Arrêter la stack
	docker compose down

docker-logs: ## Suivre les logs des services
	docker compose logs -f api ui ollama

docker-pull-model: ## Télécharger mistral:7b-instruct dans le volume Ollama du compose
	docker compose --profile pull run --rm ollama-pull

# ---------------- Nettoyage ----------------
clean: ## Nettoyer caches et builds
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .ipynb_checkpoints -exec rm -rf {} +
