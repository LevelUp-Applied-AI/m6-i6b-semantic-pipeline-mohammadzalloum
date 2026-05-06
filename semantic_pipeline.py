"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file, for example:
                  "data/climate_articles.csv"

    Returns:
        pandas DataFrame with at least a clean "text" column.
    """
    # 1. Load the CSV file
    df = pd.read_csv(filepath)

    # 2. Make sure the required text column exists
    if "text" not in df.columns:
        raise ValueError("The input CSV must contain a 'text' column.")

    # 3. Drop rows where text is missing
    df = df.dropna(subset=["text"]).copy()

    # 4. Convert text to string, remove extra spaces, and normalize whitespace
    df["text"] = (
        df["text"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # 5. Remove rows where text became empty after cleaning
    df = df[df["text"] != ""].copy()

    # 6. Keep only English texts if the language column exists
    if "language" in df.columns:
        df["language"] = df["language"].astype(str).str.lower().str.strip()
        df = df[df["language"] == "en"].copy()

    # 7. Reset the index so text positions are clean and consistent
    df = df.reset_index(drop=True)

    return df


ENTITY_LABEL_OVERRIDES = {
    # Regions / geographic areas
    "sub-saharan africa": "LOC",
    "south asia": "LOC",
    "middle east": "LOC",
    "the middle east": "LOC",

    # Climate policy events / agreements
    "the global stocktake at cop28": "EVENT",
    "global stocktake at cop28": "EVENT",
    "the paris agreement": "EVENT",
    "paris agreement": "EVENT",
}


ENTITY_TEXT_DROP_LIST = {
    # spaCy sometimes extracts "Marine" alone incorrectly.
    # It is usually an adjective in this climate corpus, not a useful entity.
    "marine",
}


def normalize_entity_label(entity_text, entity_label):
    """Fix common NER label mistakes for this climate corpus."""
    normalized_text = str(entity_text).lower().strip()
    return ENTITY_LABEL_OVERRIDES.get(normalized_text, entity_label)


def should_keep_entity(entity_text):
    """Return False for low-value or incorrectly extracted entities."""
    normalized_text = str(entity_text).lower().strip()
    return normalized_text not in ENTITY_TEXT_DROP_LIST


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    # Load the English spaCy model inside the function as required
    nlp = spacy.load("en_core_web_sm")

    # This list will store one dictionary for each extracted entity
    rows = []

    # Clean texts safely while keeping the same order and indexes
    safe_texts = ["" if text is None else str(text) for text in texts]

    # Use nlp.pipe for faster batch processing instead of processing one by one
    for text_index, doc in enumerate(nlp.pipe(safe_texts, batch_size=32)):
        for ent in doc.ents:
            entity_text = ent.text.strip()

            # Skip empty entities
            if not entity_text:
                continue

            # Skip known low-value or incorrectly extracted entities
            if not should_keep_entity(entity_text):
                continue

            # Correct known label mistakes after filtering
            corrected_label = normalize_entity_label(entity_text, ent.label_)

            rows.append({
                "text_index": text_index,
                "entity_text": entity_text,
                "entity_label": corrected_label
            })

    # Always return a DataFrame with the correct columns,
    # even if no entities were found
    return pd.DataFrame(
        rows,
        columns=["text_index", "entity_text", "entity_label"]
    )

def compute_embeddings(texts, tokenizer, model, batch_size=16):
    """Compute DistilBERT mean-pooled embeddings for a list of texts.

    Args:
        texts: List of input strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.
        batch_size: Number of texts processed together.

    Returns:
        numpy array of shape (n_texts, hidden_size).
    """
    import torch

    if len(texts) == 0:
        hidden_size = model.config.hidden_size
        return np.empty((0, hidden_size))

    device = next(model.parameters()).device
    safe_texts = ["" if text is None else str(text) for text in texts]

    all_embeddings = []

    for start in range(0, len(safe_texts), batch_size):
        batch_texts = safe_texts[start:start + batch_size]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            output = model(**encoded)

        token_embeddings = output.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)

        masked_embeddings = token_embeddings * attention_mask
        summed_embeddings = masked_embeddings.sum(dim=1)
        token_counts = attention_mask.sum(dim=1).clamp(min=1)

        batch_embeddings = summed_embeddings / token_counts

        all_embeddings.append(batch_embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768).
        corpus_texts: List of strings.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples sorted by similarity descending.
    """
    query = np.asarray(query)
    corpus_embeddings = np.asarray(corpus_embeddings)

    # Compute cosine similarity:
    # similarity = dot(query, doc) / (||query|| * ||doc||)
    query_norm = np.linalg.norm(query)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1)

    similarities = (
        corpus_embeddings @ query
    ) / (corpus_norms * query_norm + 1e-8)

    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        (corpus_texts[index], float(similarities[index]))
        for index in top_indices
    ]



def build_tfidf_index(corpus_texts):
    """Build a TF-IDF index for keyword-based search.

    Args:
        corpus_texts: List of document texts.

    Returns:
        vectorizer: fitted TfidfVectorizer.
        tfidf_matrix: TF-IDF matrix for the corpus.
    """
    vectorizer = TfidfVectorizer(
        stop_words="english",
        lowercase=True
    )

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    return vectorizer, tfidf_matrix


def keyword_search_tfidf(query, vectorizer, tfidf_matrix, corpus_texts, top_k=5):
    """Run keyword search using TF-IDF cosine similarity.

    Args:
        query: Raw query string.
        vectorizer: fitted TfidfVectorizer.
        tfidf_matrix: TF-IDF matrix for the corpus.
        corpus_texts: List of original document texts.
        top_k: Number of results to return.

    Returns:
        List of (text, tfidf_score) tuples sorted by score descending.
    """
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(query_vector, tfidf_matrix).ravel()

    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        (corpus_texts[index], float(scores[index]))
        for index in top_indices
    ]


def _min_max_normalize(scores):
    """Normalize scores to the range [0, 1].

    This helps make semantic scores and TF-IDF scores comparable
    before combining them in the hybrid formula.
    """
    scores = np.asarray(scores, dtype=float)

    min_score = scores.min()
    max_score = scores.max()

    if max_score == min_score:
        return np.zeros_like(scores)

    return (scores - min_score) / (max_score - min_score)


def hybrid_search(query, query_embedding, corpus_embeddings, corpus_texts,
                  vectorizer, tfidf_matrix, alpha=0.5, top_k=5):
    """Run hybrid search by combining semantic and TF-IDF scores.

    hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score

    Args:
        query: Raw query string.
        query_embedding: Query embedding with shape (768,).
        corpus_embeddings: Corpus embeddings with shape (n_texts, 768).
        corpus_texts: List of original document texts.
        vectorizer: fitted TfidfVectorizer.
        tfidf_matrix: TF-IDF matrix for the corpus.
        alpha: Weight for semantic search. 1.0 means semantic only.
        top_k: Number of results to return.

    Returns:
        List of dictionaries containing text, hybrid_score,
        semantic_score, and tfidf_score.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    query_embedding = np.asarray(query_embedding)
    corpus_embeddings = np.asarray(corpus_embeddings)

    # 1. Compute semantic cosine similarity scores
    query_norm = np.linalg.norm(query_embedding)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1)

    semantic_scores = (
        corpus_embeddings @ query_embedding
    ) / (corpus_norms * query_norm + 1e-8)

    # 2. Compute TF-IDF keyword similarity scores
    query_vector = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(query_vector, tfidf_matrix).ravel()

    # 3. Normalize both score types before combining
    semantic_scores_norm = _min_max_normalize(semantic_scores)
    tfidf_scores_norm = _min_max_normalize(tfidf_scores)

    # 4. Combine semantic and keyword scores
    hybrid_scores = (
        alpha * semantic_scores_norm
        + (1 - alpha) * tfidf_scores_norm
    )

    # 5. Select top-k results
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    results = []

    for rank, index in enumerate(top_indices, start=1):
        results.append({
            "rank": rank,
            "text": corpus_texts[index],
            "hybrid_score": float(hybrid_scores[index]),
            "semantic_score": float(semantic_scores[index]),
            "tfidf_score": float(tfidf_scores[index])
        })

    return results


def demonstrate_hybrid_search(corpus_df, embeddings, queries,
                              tokenizer, model,
                              alphas=(0.3, 0.5, 0.7, 1.0),
                              top_k=5):
    """Run Tier 1 hybrid search demo for all queries and alpha values.

    Args:
        corpus_df: DataFrame with a text column.
        embeddings: DistilBERT embeddings for the corpus.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.
        alphas: Alpha values to test.
        top_k: Number of results to show.

    Returns:
        Dictionary mapping each query to alpha-based hybrid results.
    """
    corpus_texts = corpus_df["text"].tolist()

    vectorizer, tfidf_matrix = build_tfidf_index(corpus_texts)

    all_results = {}

    for query in queries:
        query_text = str(query).strip()

        query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        all_results[query_text] = {}

        for alpha in alphas:
            results = hybrid_search(
                query=query_text,
                query_embedding=query_embedding,
                corpus_embeddings=embeddings,
                corpus_texts=corpus_texts,
                vectorizer=vectorizer,
                tfidf_matrix=tfidf_matrix,
                alpha=alpha,
                top_k=top_k
            )

            all_results[query_text][alpha] = results

    return all_results


def print_hybrid_results(hybrid_results):
    """Pretty-print Tier 1 hybrid search results and rank changes."""
    for query, alpha_results in hybrid_results.items():
        print("\n" + "=" * 80)
        print(f"Tier 1 Hybrid Search Query: {query}")
        print("=" * 80)

        previous_ranks = None

        for alpha, results in alpha_results.items():
            print(f"\nAlpha = {alpha}")
            print("-" * 40)

            current_ranks = {}

            for result in results:
                preview = result["text"][:100].replace("\n", " ")

                print(
                    f"{result['rank']}. "
                    f"Hybrid: {result['hybrid_score']:.4f} | "
                    f"Semantic: {result['semantic_score']:.4f} | "
                    f"TF-IDF: {result['tfidf_score']:.4f}"
                )
                print(f"   Text: {preview}...")

                current_ranks[result["text"]] = result["rank"]

            if previous_ranks is not None:
                changes = []

                for text, current_rank in current_ranks.items():
                    previous_rank = previous_ranks.get(text)

                    if previous_rank is None:
                        changes.append(
                            f"New result entered top-5 at rank {current_rank}"
                        )
                    elif previous_rank != current_rank:
                        changes.append(
                            f"Result moved from rank {previous_rank} "
                            f"to rank {current_rank}"
                        )

                if changes:
                    print("\nRank changes compared with previous alpha:")
                    for change in changes:
                        print(f"- {change}")
                else:
                    print("\nRank changes compared with previous alpha: none")

            previous_ranks = current_ranks


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    text_to_index = {text: index for index, text in enumerate(corpus_texts)}

    enriched_results = []

    for result_text, score in search_results:
        text_index = text_to_index.get(result_text)

        if text_index is None:
            entities = []
        else:
            matched_entities = entity_df[entity_df["text_index"] == text_index]
            entities = [
                {
                    "text": row["entity_text"],
                    "label": row["entity_label"]
                }
                for _, row in matched_entities.iterrows()
            ]

        enriched_results.append({
            "text": result_text,
            "similarity": float(score),
            "entities": entities
        })

    return enriched_results


def get_entities_for_text_index(entity_df, text_index):
    """Return all entities for one document index.

    Args:
        entity_df: DataFrame with columns text_index, entity_text, entity_label.
        text_index: Integer index of the document.

    Returns:
        List of {"text": ..., "label": ...} dictionaries.
    """
    matched_entities = entity_df[entity_df["text_index"] == text_index]

    return [
        {
            "text": row["entity_text"],
            "label": row["entity_label"]
        }
        for _, row in matched_entities.iterrows()
    ]


def entity_type_filter_search(query_embedding, corpus_embeddings, corpus_texts,
                              entity_df, entity_type="ORG", top_k=5):
    """Run semantic search, then keep only documents with a specific entity type.

    Example:
        Find documents that are semantically related to the query
        and mention at least one ORG entity.

    Args:
        query_embedding: Query embedding with shape (768,).
        corpus_embeddings: Corpus embeddings with shape (n_texts, 768).
        corpus_texts: List of original document texts.
        entity_df: DataFrame returned by run_ner.
        entity_type: Entity label to filter by, such as ORG, GPE, PERSON.
        top_k: Number of filtered results to return.

    Returns:
        List of dictionaries with text, similarity, matched_entity_type,
        and entities.
    """
    # Search across the full corpus first, then filter.
    # This prevents missing valid entity matches outside the first 5 results.
    search_results = semantic_search(
        query_embedding,
        corpus_embeddings,
        corpus_texts,
        top_k=len(corpus_texts)
    )

    text_to_index = {text: index for index, text in enumerate(corpus_texts)}

    filtered_results = []

    for result_text, similarity in search_results:
        text_index = text_to_index.get(result_text)

        if text_index is None:
            continue

        entities = get_entities_for_text_index(entity_df, text_index)

        # Check whether this document contains the requested entity type
        has_entity_type = any(
            entity["label"] == entity_type
            for entity in entities
        )

        if has_entity_type:
            filtered_results.append({
                "text": result_text,
                "similarity": float(similarity),
                "matched_entity_type": entity_type,
                "entities": entities
            })

        if len(filtered_results) == top_k:
            break

    return filtered_results


def entity_boosted_search(query_embedding, corpus_embeddings, corpus_texts,
                          entity_df, target_entity, boost_amount=0.05,
                          top_k=5):
    """Boost semantic search results that mention a specific entity.

    Example:
        Boost documents mentioning "IPCC" for climate policy queries.

    Args:
        query_embedding: Query embedding with shape (768,).
        corpus_embeddings: Corpus embeddings with shape (n_texts, 768).
        corpus_texts: List of original document texts.
        entity_df: DataFrame returned by run_ner.
        target_entity: Entity text to boost, such as "IPCC".
        boost_amount: Amount added to similarity if the entity is found.
        top_k: Number of results to return.

    Returns:
        List of dictionaries with original similarity, boosted similarity,
        whether the entity matched, and entities.
    """
    if not target_entity or not str(target_entity).strip():
        raise ValueError("target_entity must be a non-empty string.")

    target_entity_normalized = str(target_entity).lower().strip()

    # Start with semantic search across the full corpus
    search_results = semantic_search(
        query_embedding,
        corpus_embeddings,
        corpus_texts,
        top_k=len(corpus_texts)
    )

    text_to_index = {text: index for index, text in enumerate(corpus_texts)}

    boosted_results = []

    for result_text, similarity in search_results:
        text_index = text_to_index.get(result_text)

        if text_index is None:
            continue

        entities = get_entities_for_text_index(entity_df, text_index)

        # Match target entity case-insensitively.
        # We use "in" so "IPCC" can match "The IPCC Working Group II".
        matched_target_entity = any(
            target_entity_normalized in entity["text"].lower()
            for entity in entities
        )

        boosted_similarity = float(similarity)

        if matched_target_entity:
            boosted_similarity += boost_amount

        boosted_results.append({
            "text": result_text,
            "original_similarity": float(similarity),
            "boosted_similarity": float(boosted_similarity),
            "target_entity": target_entity,
            "matched_target_entity": matched_target_entity,
            "entities": entities
        })

    # Sort by boosted score, not original semantic score
    boosted_results = sorted(
        boosted_results,
        key=lambda item: item["boosted_similarity"],
        reverse=True
    )

    return boosted_results[:top_k]


def demonstrate_entity_aware_search(corpus_df, entity_df, embeddings, queries,
                                    tokenizer, model,
                                    entity_type="ORG",
                                    target_entities=None,
                                    top_k=5):
    """Demonstrate Tier 2 entity-aware search on example queries.

    This demonstrates two features:
    1. Semantic search filtered by entity type.
    2. Semantic search boosted by a target entity.

    Args:
        corpus_df: DataFrame with a text column.
        entity_df: DataFrame returned by run_ner.
        embeddings: Corpus embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.
        entity_type: Entity type to filter by, such as ORG.
        target_entities: Optional dictionary mapping query text to entity text.
        top_k: Number of results to return.

    Returns:
        Dictionary mapping each query to filtered and boosted results.
    """
    corpus_texts = corpus_df["text"].tolist()

    # Default target entities for the three example queries.
    # You can change these after seeing your output.
    if target_entities is None:
        target_entities = {
            "climate adaptation strategies for water-scarce regions": "World Bank",
            "international agreements on carbon emission reduction targets": "IPCC",
            "impact of rising temperatures on biodiversity in the Middle East": "IPCC",
        }

    all_results = {}

    for query in queries:
        query_text = str(query).strip()

        query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        filtered_results = entity_type_filter_search(
            query_embedding=query_embedding,
            corpus_embeddings=embeddings,
            corpus_texts=corpus_texts,
            entity_df=entity_df,
            entity_type=entity_type,
            top_k=top_k
        )

        target_entity = target_entities.get(query_text, "IPCC")

        boosted_results = entity_boosted_search(
            query_embedding=query_embedding,
            corpus_embeddings=embeddings,
            corpus_texts=corpus_texts,
            entity_df=entity_df,
            target_entity=target_entity,
            boost_amount=0.05,
            top_k=top_k
        )

        all_results[query_text] = {
            "entity_type_filter": {
                "entity_type": entity_type,
                "results": filtered_results
            },
            "entity_boost": {
                "target_entity": target_entity,
                "results": boosted_results
            }
        }

    return all_results


def print_entity_aware_results(entity_aware_results):
    """Pretty-print Tier 2 entity-aware search results."""
    for query, result_groups in entity_aware_results.items():
        print("\n" + "=" * 80)
        print(f"Tier 2 Entity-Aware Search Query: {query}")
        print("=" * 80)

        # Print entity-type filter results
        entity_type = result_groups["entity_type_filter"]["entity_type"]
        filtered_results = result_groups["entity_type_filter"]["results"]

        print(f"\nEntity Type Filter: {entity_type}")
        print("-" * 40)

        for rank, result in enumerate(filtered_results, start=1):
            preview = result["text"][:100].replace("\n", " ")

            matched_entities = [
                entity for entity in result["entities"]
                if entity["label"] == entity_type
            ]

            print(f"{rank}. Similarity: {result['similarity']:.4f}")
            print(f"   Text: {preview}...")
            print(f"   Matching {entity_type} entities: {matched_entities[:5]}")

        # Print entity boost results
        target_entity = result_groups["entity_boost"]["target_entity"]
        boosted_results = result_groups["entity_boost"]["results"]

        print(f"\nEntity Boost: {target_entity}")
        print("-" * 40)

        for rank, result in enumerate(boosted_results, start=1):
            preview = result["text"][:100].replace("\n", " ")

            matched_target_entities = [
                entity for entity in result["entities"]
                if target_entity.lower() in entity["text"].lower()
            ]

            print(
                f"{rank}. Boosted: {result['boosted_similarity']:.4f} | "
                f"Original: {result['original_similarity']:.4f} | "
                f"Matched: {result['matched_target_entity']}"
            )
            print(f"   Text: {preview}...")
            print(f"   Matching target entities: {matched_target_entities[:5]}")
            print(f"   Entities: {result['entities'][:5]}")


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding using the injected tokenizer and model
    2. Perform semantic search against the corpus embeddings
    3. Enrich the search results with named entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer already loaded by the caller.
        model: Hugging Face model already loaded by the caller.

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    if "text" not in corpus_df.columns:
        raise ValueError("corpus_df must contain a 'text' column.")

    corpus_texts = corpus_df["text"].tolist()

    if len(corpus_texts) != len(embeddings):
        raise ValueError(
            "The number of corpus texts must match the number of embeddings."
        )

    pipeline_results = {}

    for query in queries:
        query_text = str(query).strip()

        query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        search_results = semantic_search(
            query_embedding,
            embeddings,
            corpus_texts
        )

        enriched_results = enrich_with_entities(
            search_results,
            entity_df,
            corpus_texts
        )

        pipeline_results[query_text] = enriched_results

    return pipeline_results




class SemanticIndexer:
    """Build, save, load, and update a semantic search index.

    The index stores:
    1. Document texts
    2. Document embeddings
    3. Extracted named entities
    4. Metadata about the index
    """

    def __init__(self, index_dir="semantic_index"):
        self.index_dir = Path(index_dir)
        self.embeddings_path = self.index_dir / "embeddings.npy"
        self.documents_path = self.index_dir / "documents.json"
        self.entities_path = self.index_dir / "entities.json"
        self.metadata_path = self.index_dir / "metadata.json"

    def build(self, corpus_df, tokenizer, model):
        """Build the index from scratch.

        This computes document embeddings and entities one time,
        then saves everything to disk.

        Args:
            corpus_df: DataFrame with a clean 'text' column.
            tokenizer: Hugging Face tokenizer.
            model: Hugging Face model.

        Returns:
            Dictionary with index metadata.
        """
        if "text" not in corpus_df.columns:
            raise ValueError("corpus_df must contain a 'text' column.")

        corpus_texts = corpus_df["text"].tolist()

        print("Building Tier 3 index...")
        print(f"Documents: {len(corpus_texts)}")

        entity_df = run_ner(corpus_texts)
        embeddings = compute_embeddings(corpus_texts, tokenizer, model)

        return self.save_index(
            corpus_texts=corpus_texts,
            embeddings=embeddings,
            entity_df=entity_df
        )

    def build_from_existing(self, corpus_df, embeddings, entity_df):
        """Build the index from already-computed embeddings and entities.

        This is useful in your current script because you already compute
        embeddings and entities before reaching Tier 3.
        """
        if "text" not in corpus_df.columns:
            raise ValueError("corpus_df must contain a 'text' column.")

        corpus_texts = corpus_df["text"].tolist()

        if len(corpus_texts) != len(embeddings):
            raise ValueError(
                "Number of corpus texts must match number of embeddings."
            )

        return self.save_index(
            corpus_texts=corpus_texts,
            embeddings=embeddings,
            entity_df=entity_df
        )

    def save_index(self, corpus_texts, embeddings, entity_df):
        """Save texts, embeddings, entities, and metadata to disk."""
        self.index_dir.mkdir(parents=True, exist_ok=True)

        embeddings = np.asarray(embeddings)

        if len(corpus_texts) != len(embeddings):
            raise ValueError(
                "Number of corpus texts must match number of embeddings."
            )

        # Convert entity records to JSON-safe dictionaries
        entity_records = entity_df.to_dict(orient="records")

        for record in entity_records:
            record["text_index"] = int(record["text_index"])
            record["entity_text"] = str(record["entity_text"])
            record["entity_label"] = str(record["entity_label"])

        metadata = {
            "num_documents": int(len(corpus_texts)),
            "embedding_shape": list(embeddings.shape),
            "num_entities": int(len(entity_records)),
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "files": {
                "embeddings": str(self.embeddings_path),
                "documents": str(self.documents_path),
                "entities": str(self.entities_path),
                "metadata": str(self.metadata_path),
            }
        }

        np.save(self.embeddings_path, embeddings)

        with open(self.documents_path, "w", encoding="utf-8") as f:
            json.dump(corpus_texts, f, ensure_ascii=False, indent=2)

        with open(self.entities_path, "w", encoding="utf-8") as f:
            json.dump(entity_records, f, ensure_ascii=False, indent=2)

        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        return metadata

    def load_index(self):
        """Load a pre-built index from disk."""
        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"Missing embeddings file: {self.embeddings_path}"
            )

        if not self.documents_path.exists():
            raise FileNotFoundError(
                f"Missing documents file: {self.documents_path}"
            )

        if not self.entities_path.exists():
            raise FileNotFoundError(
                f"Missing entities file: {self.entities_path}"
            )

        embeddings = np.load(self.embeddings_path)

        with open(self.documents_path, "r", encoding="utf-8") as f:
            corpus_texts = json.load(f)

        with open(self.entities_path, "r", encoding="utf-8") as f:
            entity_records = json.load(f)

        entity_df = pd.DataFrame(
            entity_records,
            columns=["text_index", "entity_text", "entity_label"]
        )

        return corpus_texts, embeddings, entity_df

    def add_documents(self, new_texts, tokenizer, model):
        """Add new documents without recomputing existing embeddings.

        Only the new documents are embedded and processed with NER.
        The old embeddings are loaded from disk and reused as-is.
        """
        clean_new_texts = [
            str(text).strip()
            for text in new_texts
            if str(text).strip()
        ]

        if not clean_new_texts:
            print("No valid new documents to add.")
            return self.load_metadata()

        corpus_texts, embeddings, entity_df = self.load_index()

        old_count = len(corpus_texts)

        print(f"Adding {len(clean_new_texts)} new documents...")
        print(f"Existing documents kept without recomputing: {old_count}")

        new_embeddings = compute_embeddings(clean_new_texts, tokenizer, model)
        new_entity_df = run_ner(clean_new_texts)

        # Shift text_index so new entities point to the new document positions
        if not new_entity_df.empty:
            new_entity_df["text_index"] = new_entity_df["text_index"] + old_count

        updated_texts = corpus_texts + clean_new_texts
        updated_embeddings = np.vstack([embeddings, new_embeddings])
        updated_entity_df = pd.concat(
            [entity_df, new_entity_df],
            ignore_index=True
        )

        return self.save_index(
            corpus_texts=updated_texts,
            embeddings=updated_embeddings,
            entity_df=updated_entity_df
        )

    def load_metadata(self):
        """Load index metadata if it exists."""
        if not self.metadata_path.exists():
            return {}

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)


class SemanticSearcher:
    """Search a pre-built semantic index.

    Important:
    This class does not compute corpus embeddings.
    It only loads stored embeddings and searches them.
    """

    def __init__(self, index_dir="semantic_index"):
        self.index_dir = Path(index_dir)
        self.indexer = SemanticIndexer(index_dir)
        self.corpus_texts = None
        self.embeddings = None
        self.entity_df = None
        self.normalized_embeddings = None

        self.load()

    def load(self):
        """Load the pre-built index into memory."""
        self.corpus_texts, self.embeddings, self.entity_df = (
            self.indexer.load_index()
        )

        # Pre-normalize document embeddings once for faster cosine search
        embedding_norms = np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        self.normalized_embeddings = self.embeddings / (embedding_norms + 1e-8)

    def search(self, query_embedding, top_k=5):
        """Search using a pre-computed query embedding.

        Args:
            query_embedding: numpy array of shape (768,).
            top_k: Number of results to return.

        Returns:
            List of enriched result dictionaries.
        """
        query_embedding = np.asarray(query_embedding)

        query_norm = np.linalg.norm(query_embedding)
        normalized_query = query_embedding / (query_norm + 1e-8)

        similarities = self.normalized_embeddings @ normalized_query

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in top_indices:
            text = self.corpus_texts[index]
            similarity = float(similarities[index])

            matching_entities = self.entity_df[
                self.entity_df["text_index"] == index
            ]

            entities = [
                {
                    "text": row["entity_text"],
                    "label": row["entity_label"]
                }
                for _, row in matching_entities.iterrows()
            ]

            results.append({
                "text": text,
                "similarity": similarity,
                "entities": entities
            })

        return results

    def add_documents(self, new_texts, tokenizer, model):
        """Add new documents to the index, then reload the searcher.

        This computes embeddings only for the new documents.
        Existing document embeddings are not recomputed.
        """
        metadata = self.indexer.add_documents(new_texts, tokenizer, model)
        self.load()
        return metadata


def demonstrate_tier3_index_search(corpus_df, embeddings, entity_df,
                                   queries, tokenizer, model,
                                   index_dir="semantic_index",
                                   top_k=5):
    """Demonstrate Tier 3 indexing and pre-computed search."""
    print("\n" + "=" * 80)
    print("Tier 3 Pipeline Architecture for Scale")
    print("=" * 80)

    indexer = SemanticIndexer(index_dir=index_dir)

    # Since your script already computed embeddings and entities earlier,
    # we save those existing results instead of recomputing them again here.
    metadata = indexer.build_from_existing(
        corpus_df=corpus_df,
        embeddings=embeddings,
        entity_df=entity_df
    )

    print("\nSaved index metadata:")
    print(metadata)

    searcher = SemanticSearcher(index_dir=index_dir)

    tier3_results = {}

    for query in queries:
        query_text = str(query).strip()

        # The Searcher does not compute corpus embeddings.
        # We only compute the query embedding once here.
        query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        results = searcher.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        tier3_results[query_text] = results

    return tier3_results


def print_tier3_results(tier3_results):
    """Pretty-print Tier 3 search results."""
    for query, results in tier3_results.items():
        print("\n" + "=" * 80)
        print(f"Tier 3 Precomputed Index Search Query: {query}")
        print("=" * 80)

        for rank, result in enumerate(results, start=1):
            preview = result["text"][:100].replace("\n", " ")

            print(f"{rank}. Similarity: {result['similarity']:.4f}")
            print(f"   Text: {preview}...")
            print(f"   Entities: {result['entities'][:5]}")


def benchmark_tier3_search(corpus_df, searcher, queries, tokenizer, model,
                           top_k=5, max_docs_for_on_the_fly=25):
    """Benchmark precomputed-index search vs naive on-the-fly search.

    The naive version recomputes document embeddings for a small subset
    to show why precomputed indexes are faster.

    Args:
        corpus_df: DataFrame with text column.
        searcher: SemanticSearcher with loaded precomputed index.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.
        top_k: Number of results to return.
        max_docs_for_on_the_fly: Number of docs used for slow baseline.

    Returns:
        pandas DataFrame with latency comparison.
    """
    corpus_texts = corpus_df["text"].tolist()

    if max_docs_for_on_the_fly is not None:
        baseline_texts = corpus_texts[:max_docs_for_on_the_fly]
    else:
        baseline_texts = corpus_texts

    rows = []

    for query in queries:
        query_text = str(query).strip()

        # Baseline: recompute document embeddings at query time
        start = time.perf_counter()

        baseline_embeddings = compute_embeddings(
            baseline_texts,
            tokenizer,
            model
        )

        baseline_query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        _ = semantic_search(
            baseline_query_embedding,
            baseline_embeddings,
            baseline_texts,
            top_k=top_k
        )

        on_the_fly_seconds = time.perf_counter() - start

        # Precomputed index: only compute query embedding, then search saved index
        start = time.perf_counter()

        query_embedding = compute_embeddings(
            [query_text],
            tokenizer,
            model
        )[0]

        _ = searcher.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        precomputed_seconds = time.perf_counter() - start

        speedup = on_the_fly_seconds / max(precomputed_seconds, 1e-8)

        rows.append({
            "query": query_text,
            "on_the_fly_seconds": on_the_fly_seconds,
            "precomputed_seconds": precomputed_seconds,
            "speedup": speedup,
            "baseline_docs": len(baseline_texts),
            "indexed_docs": len(searcher.corpus_texts)
        })

    return pd.DataFrame(rows)


def print_tier3_benchmark(benchmark_df):
    """Pretty-print Tier 3 benchmark results."""
    print("\n" + "=" * 80)
    print("Tier 3 Query Latency Benchmark")
    print("=" * 80)

    for _, row in benchmark_df.iterrows():
        print(f"\nQuery: {row['query']}")
        print(
            f"  On-the-fly baseline "
            f"({int(row['baseline_docs'])} docs): "
            f"{row['on_the_fly_seconds']:.4f}s"
        )
        print(
            f"  Precomputed index "
            f"({int(row['indexed_docs'])} docs): "
            f"{row['precomputed_seconds']:.4f}s"
        )
        print(f"  Speedup: {row['speedup']:.2f}x")



if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )
            if results:
                for q, enriched in results.items():
                    print(f"\nQuery: {q}")
                    for r in enriched[:5]:
                        print(f"  Score: {r['similarity']:.4f}")
                        print(f"  Text: {r['text'][:100]}...")
                        print(f"  Entities: {r['entities'][:5]}")


            # Tier 1: Hybrid Search Demo
            hybrid_results = demonstrate_hybrid_search(
                df,
                embs,
                queries,
                tokenizer,
                model,
                alphas=(0.3, 0.5, 0.7, 1.0),
                top_k=5
            )

            print_hybrid_results(hybrid_results)

            # Tier 2
            entity_aware_results = demonstrate_entity_aware_search(
                df,
                entities,
                embs,
                queries,
                tokenizer,
                model,
                entity_type="ORG",
                top_k=5
            )

            print_entity_aware_results(entity_aware_results)


            # Tier 3: Precomputed Index Search Demo
            tier3_results = demonstrate_tier3_index_search(
                corpus_df=df,
                embeddings=embs,
                entity_df=entities,
                queries=queries,
                tokenizer=tokenizer,
                model=model,
                index_dir="semantic_index",
                top_k=5
            )

            print_tier3_results(tier3_results)

            searcher = SemanticSearcher(index_dir="semantic_index")

            benchmark_df = benchmark_tier3_search(
                corpus_df=df,
                searcher=searcher,
                queries=queries,
                tokenizer=tokenizer,
                model=model,
                top_k=5,
                max_docs_for_on_the_fly=25
            )

            print_tier3_benchmark(benchmark_df)