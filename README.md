# ESG_RAG — Système RAG pour rapports financiers et ESG

Système de questions/réponses sur des **rapports financiers** (10-K, 10-Q, URD,
rapports annuels) et **rapports ESG** (CSR, durabilité, DPEF, CDP, GRI), avec
**citations traçables** et **détection d'hallucinations** à trois niveaux.



[![python](https://img.shields.io/badge/python-3.11--3.12-blue)]()
[![tests](https://img.shields.io/badge/tests-152%20passing-brightgreen)]()
[![coverage](https://img.shields.io/badge/coverage-71%25-yellow)]()

---

## Sommaire

- [Démo en 5 commandes](#démo-en-5-commandes)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Pré-requis](#pré-requis)
- [Installation locale](#installation-locale)
- [Workflow complet](#workflow-complet)
- [Endpoints API](#endpoints-api)
- [Détection d'hallucinations — comment ça marche](#détection-dhallucinations--comment-ça-marche)
- [Benchmark & évaluation](#benchmark--évaluation)
- [Configuration (.env)](#configuration-env)
- [Docker](#docker)
- [Structure du projet](#structure-du-projet)
- [Tests & qualité](#tests--qualité)
- [Troubleshooting](#troubleshooting)
- [Roadmap & limites connues](#roadmap--limites-connues)
- [Licence](#licence)

---

## Démo en 5 commandes

```bash
# 1. Installer uv si absent
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Installer le projet + télécharger le LLM
make install-dev
cp .env.example .env
ollama serve &
make ollama-pull            # mistral:7b-instruct (~4.4 GB la première fois)

# 3. Ingester + indexer les PDFs présents dans data/raw/
make ingest && make index

# 4. Poser une question en CLI
make ask Q="Quelles sont les émissions Scope 1 de TotalAcme ?"

# 5. (Optionnel) Lancer API + UI
make api & make ui          # → http://localhost:8501
```

---

## Architecture

```
                          ┌────────────────────────────┐
                          │      Rapports PDF          │
                          │ (10-K, URD, CSR, DPEF, …)  │
                          └─────────────┬──────────────┘
                                        ▼
                  ┌──────────────────────────────────────────┐
                  │             Ingestion                     │
                  │  pdfplumber → cleaning → chunking         │
                  │  + extraction métadonnées (langue, type,  │
                  │  entreprise, année, devise, secteur)      │
                  └─────────────┬─────────────────────────────┘
                                ▼  data/processed/*.jsonl
                  ┌──────────────────────────────────────────┐
                  │            Indexation                     │
                  │  E5 embeddings → ChromaDB persistant      │
                  │  + BM25Okapi (rank_bm25)                  │
                  └─────────────┬─────────────────────────────┘
                                ▼   query
                  ┌──────────────────────────────────────────┐
                  │       Retrieval hybride                   │
                  │   dense (Chroma) ⊕ sparse (BM25)          │
                  │   ── Reciprocal Rank Fusion ──            │
                  │   reranker cross-encoder + MMR            │
                  └─────────────┬─────────────────────────────┘
                                ▼   top-k chunks
                  ┌──────────────────────────────────────────┐
                  │           Génération                      │
                  │  LLM Ollama (mistral 7b) + prompt strict  │
                  │  → marqueurs [1] [2] inline               │
                  │  → format humain « [Source: doc.pdf, p.42] » │
                  └─────────────┬─────────────────────────────┘
                                ▼
                  ┌──────────────────────────────────────────┐
                  │     Détection d'hallucinations            │
                  │  1. NLI entailment (mDeBERTa)             │
                  │  2. Citation grounding (déterministe)     │
                  │  3. Self-consistency (N runs)             │
                  │  → confidence + decision : accept/warn/reject │
                  └─────────────┬─────────────────────────────┘
                                ▼
                         FastAPI ──► Streamlit
```

---

## Stack technique

| Couche | Composant | Choix |
|---|---|---|
| Gestion deps | **uv** | Rapide, gère Python 3.12 automatiquement |
| Orchestration | LangChain 0.3 | Splitters, intégrations Ollama / HF |
| LLM (local) | **Ollama + `mistral:7b-instruct`** | Excellent FR, ~4.4 GB RAM |
| Embeddings | **`intfloat/multilingual-e5-base`** | Multilingue FR/EN, ~280 MB |
| Reranker | **`BAAI/bge-reranker-base`** | Cross-encoder multilingue |
| NLI (hallucination) | **`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`** | Multilingue, ~280 MB |
| Vector store | **ChromaDB persistant** | Filtres metadata riches |
| Sparse search | **`rank_bm25`** | Pure Python |
| API | **FastAPI** | OpenAPI auto, SSE streaming |
| UI | **Streamlit** | Single-file multipage |
| Évaluation | Custom + **RAGAS** (optionnel) | faithfulness, answer_relevancy… |
| Conteneurs | Docker Compose | Ollama + API + UI |

---

## Pré-requis

| Outil | Version | Note |
|---|---|---|
| **Python** | 3.11 ou 3.12 | uv le télécharge automatiquement |
| **uv** | ≥ 0.5 | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| **Ollama** | ≥ 0.4 | https://ollama.com/download — ou `brew install ollama` |
| **Docker** | optionnel | Pour `make docker-up` |
| **Make** | n'importe quelle version | Préinstallé sur macOS/Linux |

Le projet est borné à **Python <3.13** car PyTorch 2.2 (dernière version avec
wheels macOS Intel) ne supporte pas Python 3.13. Cette contrainte disparaîtra
sur Apple Silicon ou Linux avec un torch plus récent.

---

## Installation locale

```bash
# 1. Cloner
git clone <repo> && cd ESG_RAG

# 2. Installer toutes les dépendances de dev (~2-3 GB avec torch)
make install-dev

# 3. Configurer l'environnement
cp .env.example .env
# Éditer .env si tu veux changer le modèle, les seuils, etc.

# 4. Lancer Ollama et télécharger le modèle
ollama serve &              # dans un terminal
make ollama-pull            # mistral:7b-instruct

# 5. (Optionnel) Activer l'accélération sur Mac Apple Silicon
# Dans .env : RAG_EMBEDDING_DEVICE=mps
```

---

## Workflow complet

### 1. Apporter des PDFs

Place tes rapports dans `data/raw/` ou utilise le script de téléchargement :

```bash
# Liste éditable dans scripts/samples.json
make download-samples
```

### 2. Ingestion

```bash
make ingest                 # data/raw/*.pdf → data/processed/<hash>.jsonl
```

Pour chaque PDF :
- Extraction texte + tables (pdfplumber, tables en markdown)
- Nettoyage (hyphens, headers répétés, numéros de page)
- Détection automatique : entreprise, année, type (financier/ESG), langue,
  devise, secteur
- Chunking sémantique (1000 chars, overlap 150)
- Persistance JSONL avec métadonnées riches

### 3. Indexation

```bash
make index                  # → data/vector_db/ (Chroma) + bm25.pkl
make reindex                # purge + recompute
```

### 4. Interroger

**CLI** :
```bash
make ask Q="Quelle est la cible de neutralité carbone ?"
```

**API** :
```bash
make api                    # http://localhost:8000/docs

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Scope 1 émissions 2023 ?","top_k":5}'
```

**UI** :
```bash
make ui                     # http://localhost:8501
```

### 5. Évaluer

```bash
make benchmark              # dataset par défaut, métriques custom
make benchmark-ragas        # + RAGAS (lent, requiert uv sync --extra eval)
```

---

## Endpoints API

| Méthode | URL | Description |
|---|---|---|
| `GET`    | `/`                          | Redirige vers `/docs` (Swagger) |
| `GET`    | `/health`                    | État ChromaDB + BM25 + nb chunks |
| `GET`    | `/stats`                     | Breakdown par langue / type / entreprise |
| `GET`    | `/documents`                 | Liste agrégée des documents indexés |
| `DELETE` | `/documents/{document_id}`   | Supprime un document |
| `POST`   | `/ingest`                    | Upload PDF (multipart) → ingestion + indexation |
| `POST`   | `/query`                     | Pipeline RAG complet → réponse + citations + report |
| `POST`   | `/query/stream`              | SSE : tokens en flux + event `done` final |

**Exemple `POST /query`** — réponse :

```json
{
  "question": "Quelles sont les émissions Scope 1 de TotalAcme ?",
  "answer": "Le Scope 1 a baissé de 12% en 2023 [Source: rapport.pdf, p.2].",
  "answer_raw": "Le Scope 1 a baissé de 12% en 2023 [1].",
  "citations": [
    {
      "citation_id": 1,
      "chunk_id": "a1f0558ffe90-c00001",
      "source_path": "/data/raw/rapport.pdf",
      "page_start": 2,
      "page_end": 2,
      "company": "TotalAcme S.A",
      "fiscal_year": 2023,
      "snippet": "TotalAcme a réduit ses émissions Scope 1 de 12% …"
    }
  ],
  "no_answer": false,
  "confidence": 0.82,
  "hallucination_score": 0.18,
  "hallucination_report": {
    "nli_score": 0.91,
    "grounding_score": 1.0,
    "consistency_score": 1.0,
    "decision": "accept",
    "reasons": [],
    "suspicious_passages": []
  }
}
```

---

## Détection d'hallucinations — comment ça marche

Trois mécanismes complémentaires sont combinés en un score de confiance final
et une décision (`accept` / `warn` / `reject`).

### 1. NLI entailment (`src/evaluation/nli_detector.py`)

- La réponse est découpée en phrases (regex robuste : gère `M.`, `S.A.`).
- Pour chaque phrase, on calcule la probabilité d'entailment vs **les chunks
  cités** (si la phrase contient `[N]`) sinon vs tous les chunks fournis.
- Modèle : `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (multilingue, charge
  paresseusement, fallback gracieux si indispo).
- Score global = moyenne pondérée (×2 pour les phrases avec chiffres).
- Une phrase est *supportée* si `entailment ≥ 0.5`.

### 2. Citation grounding (`src/evaluation/citation_grounding.py`)

- Déterministe, **pas de modèle ML**.
- Pour chaque chiffre dans la réponse, on vérifie qu'il apparaît dans le chunk
  cité (ou dans n'importe quel chunk fourni).
- Normalisation FR/EN : `"1 234,56"` ≡ `"1234.56"`, `"12 %"` → `"12"`, etc.
- Score = ratio chiffres trouvés dans **chunks cités**.

### 3. Self-consistency (`src/evaluation/self_consistency.py`)

- Génère **N réponses** (`RAG_HALLUCINATION_SELF_CONSISTENCY_N=3`).
- Mesure : Jaccard des chiffres + similarité cosine des embeddings.
- Coût : N appels LLM → **désactivé par défaut** ; activer avec
  `--self-consistency` dans `ask` ou `"use_self_consistency": true` dans `/query`.

### Score final & décision

```
confidence = 0.40 × NLI + 0.40 × grounding + 0.20 × consistency
hallucination_score = 1 - confidence

decision =
  REJECT  si confidence < RAG_CONFIDENCE_THRESHOLD   (défaut 0.40)
  WARN    si hallucination_score ≥ RAG_HALLUCINATION_THRESHOLD
             ou passages suspects présents
  ACCEPT  sinon
```

Si `decision = reject` et `RAG_REFUSE_BELOW_CONFIDENCE=true`, la réponse est
automatiquement convertie en refus avec les raisons listées.

---

## Benchmark & évaluation

Dataset Q/R intégré (`src/evaluation/dataset.py`) — 5 questions FR sur le PDF
synthétique TotalAcme 2023, couvrant Scope 1, Scope 3, diversité, framework
climatique, neutralité carbone.

```bash
make save-dataset       # exporte le sample dans data/eval/totalacme_fr.json
make benchmark          # joue le dataset, exporte un rapport JSON
make benchmark-ragas    # idem + RAGAS (faithfulness, answer_relevancy…)
```

Rapport JSON exporté dans `data/processed/benchmarks/<dataset>_<timestamp>.json` :

```json
{
  "timestamp": "2026-05-12T...",
  "dataset": {"name": "totalacme_fr_v1", "n": 5},
  "aggregate": {
    "n_examples": 5,
    "number_recall": 0.80,
    "keyword_recall": 0.85,
    "citation_validity": 1.00,
    "context_recall": 0.95,
    "retrieval_hit": 1.00,
    "decision_accuracy": 1.00,
    "avg_confidence": 0.78,
    "avg_hallucination": 0.22,
    "decision_counts": {"accept": 4, "warn": 1}
  },
  "results": [ /* détail par question */ ]
}
```

---

## Configuration (.env)

Toutes les options sont préfixées `RAG_`. Voir `.env.example` pour la liste
complète. Les plus utiles :

| Variable | Défaut | Description |
|---|---|---|
| `RAG_LLM_MODEL` | `mistral:7b-instruct` | Modèle Ollama. Alternatives : `llama3.1:8b`, `qwen2.5:7b` |
| `RAG_EMBEDDING_DEVICE` | `cpu` | Mettre `mps` sur Mac Apple Silicon |
| `RAG_CHUNK_SIZE` / `_OVERLAP` | 1000 / 150 | Taille des chunks |
| `RAG_RETRIEVAL_TOP_K` | 10 | Top-k avant reranking |
| `RAG_RETRIEVAL_BM25_WEIGHT` | 0.4 | Poids BM25 dans la fusion |
| `RAG_RETRIEVAL_USE_MMR` | true | Diversification MMR |
| `RAG_CONFIDENCE_THRESHOLD` | 0.40 | En dessous : refus |
| `RAG_HALLUCINATION_THRESHOLD` | 0.50 | Au-dessus : warn |
| `RAG_REFUSE_BELOW_CONFIDENCE` | true | Convertit reject en refus humain |
| `RAG_API_URL` (UI) | `http://localhost:8000` | URL de l'API pour Streamlit |

---

## Docker

```bash
make docker-build           # build de l'image
make docker-pull-model      # télécharge mistral dans le volume Ollama
make docker-up              # démarre Ollama + API + UI
make docker-logs            # suit les logs
make docker-down            # arrête tout
```

Services exposés :
- **Ollama** : `localhost:11434`
- **API** : `localhost:8000` (`/docs` pour Swagger)
- **UI** : `localhost:8501`

> Sur Mac Apple Silicon, l'accélération **Metal d'Ollama n'est pas disponible
> dans Docker**. Pour des perfs LLM correctes, lance Ollama en natif et pointe
> l'API vers `http://host.docker.internal:11434` (voir commentaire en tête de
> `docker-compose.yml`).

---

## Structure du projet

```
ESG_RAG/
├── src/
│   ├── ingestion/             # PDF → chunks enrichis
│   │   ├── pdf_loader.py
│   │   ├── chunking.py
│   │   ├── metadata_extractor.py
│   │   ├── preprocessing.py
│   │   └── pipeline.py
│   ├── retrieval/             # Embeddings + vector store + BM25 + hybrid + rerank
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── bm25.py
│   │   ├── retriever.py
│   │   ├── reranker.py
│   │   └── index.py
│   ├── generation/            # Prompts + LLM Ollama + citations
│   │   ├── prompts.py
│   │   ├── citation_manager.py
│   │   ├── llm_chain.py
│   │   └── ask.py
│   ├── evaluation/            # Hallucination + métriques + benchmark
│   │   ├── nli_detector.py
│   │   ├── citation_grounding.py
│   │   ├── self_consistency.py
│   │   ├── confidence_scorer.py
│   │   ├── hallucination_detector.py
│   │   ├── metrics.py
│   │   ├── dataset.py
│   │   ├── benchmark.py
│   │   └── ragas_eval.py
│   ├── api/                   # FastAPI
│   ├── ui/                    # Streamlit + APIClient httpx
│   └── config/                # Settings (pydantic-settings) + logging structlog
├── tests/                     # 152 tests pytest
├── scripts/
│   ├── download_samples.py    # téléchargement de rapports publics
│   ├── run_benchmark.py       # CLI benchmark
│   └── samples.json           # URLs FR (TotalEnergies, Danone, L'Oréal…)
├── data/
│   ├── raw/                   # PDFs originaux
│   ├── processed/             # Chunks JSONL + rapports benchmark
│   ├── vector_db/             # ChromaDB persistant + bm25.pkl
│   └── eval/                  # Datasets Q/R (édités)
├── pyproject.toml             # uv-managed
├── uv.lock
├── Makefile
├── docker-compose.yml
└── Dockerfile
```

---

## Tests & qualité

```bash
make test               # 152 tests, ~10s sans modèles
make test-cov           # + rapport HTML dans htmlcov/
make lint               # ruff
make typecheck          # mypy strict
make smoke-test         # ruff + mypy + pytest
make format             # ruff --fix + black
```

| Métrique | Valeur |
|---|---|
| Tests | **152 passing** |
| Coverage globale | **~71 %** |
| Modules core | 80-100 % |
| Wrappers modèles | 38-46 % (chargement HF non couvert) |

---

## Troubleshooting

| Symptôme | Cause probable | Fix |
|---|---|---|
| `Échec d'appel Ollama` à la première requête | `ollama serve` n'est pas lancé | `ollama serve` dans un autre terminal |
| Réponse vide / refus systématique | Modèle Ollama pas téléchargé | `make ollama-pull` |
| `Failed to initialize NumPy` warning | torch 2.2 compilé contre numpy 1.x | Bénin, ignorer (ou downgrade numpy<2) |
| Première requête très lente | Téléchargement de E5 + bge-reranker (~560 MB) | Normal ; ensuite tout est en cache HF |
| `EmptyDocumentError` à l'ingestion | PDF scanné sans couche texte | OCRiser le PDF (Tesseract, etc.) — pas géré au MVP |
| `make ingest` ne trouve rien | Aucun PDF dans `data/raw/` | `make download-samples` ou drop manuel |
| ChromaDB collection corrompue | Version Chroma changée | `rm -rf data/vector_db/* && make reindex` |
| UI ne joint pas l'API en Docker | URL hardcodée | Compose injecte `RAG_API_URL=http://api:8000` automatiquement |
| `make benchmark` : base vide | Pas d'index | `make ingest && make index` d'abord |

---

## Roadmap & limites connues

**Limites actuelles**
- Pas d'OCR : les PDFs scannés sans couche texte sont rejetés.
- Détection d'entreprise heuristique (regex sur suffixes juridiques) — peut
  rater des marques sans suffixe.
- Self-consistency coûteuse (N appels LLM) — désactivée par défaut.
- Pas de fine-tuning des modèles ; reposent sur le multilingue out-of-the-box.

**Améliorations possibles**
- Support OCR (Tesseract, Marker, surya)
- Caching Redis des embeddings d'une session
- Streaming UI (les tokens arrivent au fur et à mesure dans Streamlit)
- Support d'autres providers LLM (Anthropic / OpenAI) via le `LLMProtocol`
  déjà en place
- Évaluation cross-rapports (même entreprise, années différentes)
- Génération de graphiques inline depuis les tables financières extraites

---


