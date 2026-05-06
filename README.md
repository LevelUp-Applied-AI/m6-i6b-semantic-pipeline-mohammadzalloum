# Climate Semantic Search Pipeline

## Overview

This project implements an end-to-end NLP pipeline that combines **Named Entity Recognition (NER)** with **embedding-based semantic search** on a climate article corpus.

The pipeline uses:

- **spaCy** for Named Entity Recognition
- **DistilBERT** for document and query embeddings
- **Cosine similarity** for semantic retrieval
- **TF-IDF** for keyword-based retrieval
- **Hybrid search** to combine semantic and keyword relevance
- **Entity-aware filtering and boosting**
- **Precomputed indexing** for faster query-time search

The final pipeline processes climate articles, extracts important entities, computes dense embeddings, retrieves semantically relevant documents, and enriches each result with its detected entities.

---

## Project Goal

The goal of this project is to build a searchable NLP pipeline that can answer climate-related queries by retrieving articles based on meaning, not only exact keyword overlap.

The project connects two NLP techniques:

1. **NER** — to identify important entities such as organizations, countries, dates, money amounts, climate agreements, and reports.
2. **Embeddings** — to represent documents and queries as dense vectors for semantic search.

---

## Features

### Base Pipeline

- Loads and preprocesses climate article data.
- Removes missing or empty text rows.
- Filters English articles when a `language` column is available.
- Extracts named entities using `en_core_web_sm`.
- Computes DistilBERT embeddings using attention-mask-aware mean pooling.
- Performs semantic search with cosine similarity.
- Enriches search results with named entities.

### NER Post-Processing

A lightweight post-processing layer corrects recurring entity-label issues in the climate corpus.

Examples:

- `Sub-Saharan Africa` → `LOC`
- `South Asia` → `LOC`
- `The Global Stocktake at COP28` → `EVENT`
- `Paris Agreement` → `EVENT`

It also removes low-value incorrect standalone entities such as `Marine`.

### Tier 1 — Hybrid Search

Adds TF-IDF keyword search and combines it with semantic search:

```python
hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score
```

Tested alpha values:

- `0.3`
- `0.5`
- `0.7`
- `1.0`

Lower alpha values give more weight to keyword overlap.  
Higher alpha values give more weight to semantic meaning.

### Tier 2 — Entity-Aware Search

Adds entity-aware retrieval features:

- Filter results by entity type, such as `ORG`.
- Boost results that mention a target entity, such as `IPCC` or `World Bank`.

This is useful for climate policy and governance queries where institutions, reports, and organizations matter.

### Tier 3 — Precomputed Index Architecture

Adds two architecture classes:

- `SemanticIndexer`
- `SemanticSearcher`

The indexer saves:

- `embeddings.npy`
- `documents.json`
- `entities.json`
- `metadata.json`

The searcher loads the precomputed index and performs query-time search without recomputing document embeddings.

---

## Project Structure

```text
.
├── data/
│   ├── climate_articles.csv
│   └── example_queries.txt
├── tests/
├── semantic_pipeline.py
├── requirements.txt
├── setup.sh
├── README.md
└── semantic_index/          # Generated at runtime; should not be committed
```

### Main Files

| File | Purpose |
|---|---|
| `semantic_pipeline.py` | Main implementation for preprocessing, NER, embeddings, search, tiers, indexing, and benchmarking |
| `data/climate_articles.csv` | Climate article corpus |
| `data/example_queries.txt` | Example queries used for the demo |
| `requirements.txt` | Python dependencies |
| `setup.sh` | Optional setup script |
| `tests/` | Project tests |
| `semantic_index/` | Generated precomputed index files |

---

## Requirements

Recommended environment:

- Python 3.10+
- Virtual environment
- CPU is enough for this project, but GPU can speed up embedding generation

Main dependencies:

- `numpy`
- `pandas`
- `spacy`
- `scikit-learn`
- `torch`
- `transformers`
- `pytest`

The project also requires the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

---

## Installation

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the spaCy model

```bash
python -m spacy download en_core_web_sm
```

### Optional: Use the setup script

If `setup.sh` is configured and executable:

```bash
chmod +x setup.sh
./setup.sh
```

---

## How to Run

Run the full pipeline:

```bash
python semantic_pipeline.py
```

This will:

1. Load and preprocess the climate articles.
2. Run NER.
3. Compute DistilBERT embeddings.
4. Run semantic search for the example queries.
5. Run Tier 1 hybrid search.
6. Run Tier 2 entity-aware search.
7. Build and query a Tier 3 precomputed semantic index.
8. Print benchmark results.

---

## Example Output

A successful run should start with output similar to:

```text
Loaded 132 texts
Extracted 1201 entities
Embedding matrix shape: (132, 768)
```

Example semantic search query:

```text
Query: climate adaptation strategies for water-scarce regions
```

Example top result:

```text
Score: 0.8213
Text: The World Bank announced a $12.5 billion climate adaptation fund...
Entities: The World Bank, $12.5 billion, June 2024, Sub-Saharan Africa, South Asia
```

---

## Methodology

### 1. Data Loading and Preprocessing

The pipeline reads the climate article CSV file, removes invalid text rows, normalizes whitespace, and resets the index so document positions match later entity references.

### 2. Named Entity Recognition

spaCy extracts named entities from each article.

Each entity is stored with:

- `text_index`
- `entity_text`
- `entity_label`

This makes it possible to attach entities back to search results later.

### 3. NER Post-Processing

A small rule-based correction layer fixes recurring mistakes from the general-purpose spaCy model.

This improves the quality of entity-aware search without adding unnecessary model complexity.

### 4. Embedding Generation

DistilBERT converts each article into a dense vector.

The implementation uses mean pooling over the last hidden state while ignoring padding tokens through the attention mask.

Output shape:

```text
(number_of_documents, 768)
```

### 5. Semantic Search

The query is embedded using the same DistilBERT model.

The pipeline then computes cosine similarity between the query embedding and all document embeddings.

### 6. Entity Enrichment

Each search result is enriched with the named entities extracted from the matching document.

This makes the output easier to interpret and helps explain why a result may be relevant.

### 7. Hybrid Search

TF-IDF search is combined with semantic search to balance:

- exact keyword overlap
- broader semantic meaning

This is useful because some queries depend on exact terms, while others depend more on conceptual similarity.

### 8. Entity-Aware Search

Entity-aware search adds structured retrieval behavior:

- Filter documents by entity type
- Boost documents that mention a target entity

For example:

- Boost `IPCC` for climate science or policy queries.
- Boost `World Bank` for climate finance or adaptation queries.
- Filter by `ORG` to focus on institution-related results.

### 9. Precomputed Indexing

The indexing layer saves documents, embeddings, entities, and metadata to disk.

This avoids recomputing document embeddings every time a query runs.

---

## Results and Key Findings

Final run summary:

```text
Loaded 132 texts
Extracted 1201 entities
Embedding matrix shape: (132, 768)
```

Generated index metadata:

```text
num_documents = 132
embedding_shape = [132, 768]
num_entities = 1201
```

### Key Observations

- Semantic search returned relevant climate articles even when exact query words were not repeated.
- TF-IDF helped when exact terms such as policy names, emissions, or targets mattered.
- Hybrid search showed clear ranking changes across alpha values.
- Entity-aware search improved result control by prioritizing documents mentioning entities such as `IPCC` and `World Bank`.
- NER post-processing improved entity quality for locations and climate-policy events.
- Precomputed indexing separated indexing from querying and made the architecture more scalable.

---

## Testing and Verification

Run syntax validation:

```bash
python -m py_compile semantic_pipeline.py
```

Run tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -v
```

Run the full pipeline:

```bash
python semantic_pipeline.py
```

Recommended final verification:

```bash
python -m py_compile semantic_pipeline.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -v
python semantic_pipeline.py
```

---

## Notes and Assumptions

- The project uses `en_core_web_sm`, a small general-purpose spaCy model.
- Some NER mistakes are expected because the model is not climate-domain-specific.
- A lightweight post-processing layer corrects the most visible recurring issues.
- The generated `semantic_index/` directory should not be committed to Git.
- The index can be regenerated by running the pipeline.

Add this to `.gitignore`:

```gitignore
semantic_index/
```

---

## Limitations

- The current search uses NumPy-based similarity search, which is fine for a small corpus but not ideal for millions of documents.
- NER quality depends on the spaCy model and the post-processing rules.
- DistilBERT embeddings are useful, but larger or sentence-specialized embedding models may improve retrieval quality.
- The benchmark is meant to show the benefit of precomputed indexing, not to represent production-scale performance.

---

## Future Improvements

Potential future improvements:

- Replace NumPy search with FAISS, Chroma, Pinecone, or Weaviate for large-scale vector search.
- Use a stronger or domain-specific NER model for climate entities.
- Add a command-line interface with flags for base search, Tier 1, Tier 2, and Tier 3.
- Cache query embeddings for repeated queries.
- Store document metadata and entities in a database.
- Add evaluation metrics for retrieval quality.
- Add more robust tests for ranking behavior and entity-aware search.

---

## Summary

This project demonstrates a complete NLP search pipeline that combines entity extraction, dense embeddings, semantic retrieval, hybrid keyword-semantic ranking, entity-aware ranking, and scalable indexing.

It goes beyond basic semantic search by making results more explainable, configurable, and closer to a production-style search architecture.
