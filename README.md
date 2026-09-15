# Eliot

Eliot is a Streamlit app for traceable exploration of fast-changing scientific literature. It retrieves arXiv papers from explicit query settings, clusters titles and abstracts into themes, labels those themes, and shows how they change over publication years.

Live app: https://ai4society-paper-searcher.streamlit.app

## Availability Notes

- The hosted app may sleep after a few idle hours because Streamlit Cloud can scale it to zero. If that happens, the first load may take a few minutes.
- Some searches may fail when arXiv rate-limits requests. Wait a few minutes and try the query again.

## What Eliot Helps You Do

| Task                     | How Eliot Supports It                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Build a traceable corpus | Search arXiv by keywords or phrases, category, date range, and sort order.                                   |
| Find topic structure     | Cluster retrieved papers with SentenceTransformer embeddings, UMAP, and HDBSCAN or Agglomerative Clustering. |
| Interpret clusters       | Extract representative terms with c-TF-IDF.                                                                  |
| Inspect change over time | Plot cluster membership by publication year with hoverable paper details.                                    |
| Audit the evidence       | Browse paper cards with metadata, abstracts, arXiv links, and PDF links.                                     |

## Workflow

```text
keywords + filters
  -> arXiv retrieval
  -> title/abstract preprocessing
  -> MiniLM embeddings
  -> UMAP reduction
  -> clustering
  -> c-TF-IDF labels
  -> temporal visualization + paper inspection
```

## Run Locally

Requires Python 3.12 and `uv`.

```bash
uv sync
uv run streamlit run src/streamlit_app.py
```

The first run may download NLTK resources and the `all-MiniLM-L6-v2` sentence-transformer model.

## Deployment Notes

- Streamlit entry point: `src/streamlit_app.py`
- Deployment dependencies: `requirements.txt`
- Project metadata: `pyproject.toml`
- Logs are configured by `src/config.json`; `ARXIV_SEARCHER_BASE_DIR` can override the base directory used for logs.

## Project Layout

```text
src/
  streamlit_app.py        # Streamlit UI and interaction flow
  composition.py          # Configures the application's current data source
  domain/                 # Source-neutral paper, request, and error models
  services/               # Provider-independent literature search boundary
  sources/arxiv.py        # arXiv query construction and result mapping
  ml/preprocessing.py     # text cleaning, embeddings, UMAP, and c-TF-IDF terms
  ml/ml_utils.py          # clustering, optimal-k heuristic, and metrics
  styles.css              # Streamlit styling

evaluation/
  datasets/               # offline arXiv-domain datasets
  notebook/               # evaluation and analysis notebooks
  results/                # metrics, rankings, samples, and visual artifacts
```



## Configuration

- `src/config.json` sets the log directory.
- `ARXIV_SEARCHER_BASE_DIR` can override the base directory used for logs.
- `pyproject.toml` and `uv.lock` are the local dependency source of truth.
- `requirements.txt` is exported for Streamlit Cloud deployment.

## Evaluation

The `evaluation/` directory contains offline experiments across arXiv domains, including configuration comparisons for document representation, dimensionality reduction, and clustering quality.

## Scope

Eliot is an exploratory aid. Cluster assignments, labels, and metrics help structure a literature search, but they should be interpreted alongside the underlying papers.
