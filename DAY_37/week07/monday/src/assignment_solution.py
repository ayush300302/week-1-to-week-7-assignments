from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


QUERY_TEXT = "wireless earbuds battery life poor"
EXPECTED_COLUMNS = {
    "review_id",
    "customer_id",
    "product_id",
    "category",
    "subcategory",
    "review_text",
    "rating",
    "sentiment_label",
    "review_date",
    "helpful_votes",
    "verified_purchase",
    "language",
    "word_count",
    "has_image",
    "device_type",
    "reviewer_city",
    "product_price",
    "seller_rating",
    "delivery_days",
    "return_flag",
}


@dataclass
class TfidfArtifacts:
    vocabulary: Dict[str, int]
    idf: np.ndarray
    matrix: csr_matrix
    tokenized_docs: List[List[str]]


def tokenize_text(text: str) -> List[str]:
    """Normalize text and keep alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def validate_and_load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load dataset with defensive checks for path and required schema."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Unable to read CSV at {csv_path}: {exc}") from exc

    missing_cols = EXPECTED_COLUMNS.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing columns: {sorted(missing_cols)}")

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    return df


def tfidf_from_scratch(texts: Sequence[str]) -> TfidfArtifacts:
    """Build TF-IDF matrix from scratch with sklearn-compatible smooth IDF."""
    tokenized_docs = [tokenize_text(t) for t in texts]
    vocab_terms = sorted({token for doc in tokenized_docs for token in doc})
    vocabulary = {term: idx for idx, term in enumerate(vocab_terms)}

    n_docs = len(tokenized_docs)
    n_terms = len(vocabulary)
    doc_freq = np.zeros(n_terms, dtype=np.int32)

    for doc in tokenized_docs:
        for token in set(doc):
            doc_freq[vocabulary[token]] += 1

    idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1.0

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    for row_idx, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        counts = Counter(doc)
        doc_len = len(doc)
        for token, count in counts.items():
            col_idx = vocabulary[token]
            tf = count / doc_len
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(tf * idf[col_idx])

    matrix = csr_matrix((data, (rows, cols)), shape=(n_docs, n_terms), dtype=np.float64)
    return TfidfArtifacts(vocabulary=vocabulary, idf=idf, matrix=matrix, tokenized_docs=tokenized_docs)


def vectorize_query(query: str, vocabulary: Dict[str, int], idf: np.ndarray) -> csr_matrix:
    """Create a sparse TF-IDF query vector using scratch vocabulary and IDF."""
    tokens = tokenize_text(query)
    if not tokens:
        return csr_matrix((1, len(vocabulary)), dtype=np.float64)

    counts = Counter(tokens)
    total = len(tokens)
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    for token, count in counts.items():
        if token not in vocabulary:
            continue
        col = vocabulary[token]
        rows.append(0)
        cols.append(col)
        data.append((count / total) * idf[col])
    return csr_matrix((data, (rows, cols)), shape=(1, len(vocabulary)), dtype=np.float64)


def rank_top_reviews(df: pd.DataFrame, tfidf_matrix: csr_matrix, query_vec: csr_matrix, top_k: int = 5) -> pd.DataFrame:
    """Rank top-k reviews by cosine similarity against query vector."""
    scores = cosine_similarity(tfidf_matrix, query_vec).ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]
    ranked = df.iloc[top_idx].copy()
    ranked["similarity"] = scores[top_idx]
    return ranked[["review_id", "category", "subcategory", "rating", "review_text", "similarity"]]


def compare_with_sklearn(texts: Sequence[str], vocabulary: Dict[str, int], scratch_matrix: csr_matrix) -> float:
    """Compare scratch TF-IDF matrix with sklearn using aligned vocabulary."""
    vectorizer = TfidfVectorizer(
        vocabulary=vocabulary,
        token_pattern=r"(?u)\b\w+\b",
        lowercase=True,
        use_idf=True,
        smooth_idf=True,
        norm=None,
    )
    sk_matrix = vectorizer.fit_transform(texts)
    diff = scratch_matrix - sk_matrix
    row_l2 = np.sqrt(diff.multiply(diff).sum(axis=1)).A1
    return float(np.mean(row_l2))


def highest_avg_tfidf_word_in_electronics(df: pd.DataFrame, tfidf_matrix: csr_matrix, vocabulary: Dict[str, int]) -> Tuple[str, float]:
    """Find word with maximum average TF-IDF in Electronics category."""
    mask = df["category"].astype(str).str.lower() == "electronics"
    elec_indices = np.where(mask.to_numpy())[0]
    if len(elec_indices) == 0:
        return "", 0.0

    elec_matrix = tfidf_matrix[elec_indices]
    avg_scores = np.asarray(elec_matrix.mean(axis=0)).ravel()
    best_idx = int(avg_scores.argmax())
    reverse_vocab = {idx: term for term, idx in vocabulary.items()}
    return reverse_vocab[best_idx], float(avg_scores[best_idx])


def compute_manual_metrics(df: pd.DataFrame, tokenized_docs: Sequence[Sequence[str]], target_word: str = "fabric") -> Dict[str, object]:
    """Compute Q2 values and include explicit arithmetic trace."""
    n_docs = len(tokenized_docs)
    clothing_df = df[df["category"].astype(str).str.lower() == "clothing"].reset_index(drop=False)
    if len(clothing_df) < 42:
        raise ValueError("Fewer than 42 clothing reviews available for Doc_42 computation.")

    doc_global_idx = int(clothing_df.loc[41, "index"])
    doc_tokens = tokenized_docs[doc_global_idx]
    doc_len = len(doc_tokens) if doc_tokens else 1
    target_count = doc_tokens.count(target_word)
    tf_fabric = target_count / doc_len

    def idf_for(term: str) -> Tuple[int, float]:
        df_term = sum(1 for doc in tokenized_docs if term in set(doc))
        idf_val = math.log((1 + n_docs) / (1 + df_term)) + 1.0
        return df_term, idf_val

    fabric_df, idf_fabric = idf_for("fabric")
    the_df, idf_the = idf_for("the")
    embroidery_df, idf_embroidery = idf_for("embroidery")
    tfidf_fabric = tf_fabric * idf_fabric

    arithmetic_steps = [
        f"Doc_42 in Clothing subset maps to global row index {doc_global_idx}.",
        f"Count('fabric' in Doc_42) = {target_count}; total tokens in Doc_42 = {doc_len}.",
        f"TF('fabric', Doc_42) = {target_count}/{doc_len} = {tf_fabric:.8f}",
        f"IDF('fabric') = ln((1 + {n_docs})/(1 + {fabric_df})) + 1 = {idf_fabric:.8f}",
        f"TF-IDF('fabric', Doc_42) = {tf_fabric:.8f} * {idf_fabric:.8f} = {tfidf_fabric:.8f}",
        f"IDF('the') = ln((1 + {n_docs})/(1 + {the_df})) + 1 = {idf_the:.8f}",
        f"IDF('embroidery') = ln((1 + {n_docs})/(1 + {embroidery_df})) + 1 = {idf_embroidery:.8f}",
    ]

    return {
        "doc_42_global_index": doc_global_idx,
        "tf_fabric_doc_42": tf_fabric,
        "idf_fabric": idf_fabric,
        "tfidf_fabric_doc_42": tfidf_fabric,
        "idf_the": idf_the,
        "idf_embroidery": idf_embroidery,
        "arithmetic_steps": arithmetic_steps,
    }


def bm25_scores_for_query(
    tokenized_docs: Sequence[Sequence[str]],
    vocabulary: Dict[str, int],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute BM25 relevance scores for query against all reviews."""
    n_docs = len(tokenized_docs)
    doc_lengths = np.array([len(doc) for doc in tokenized_docs], dtype=np.float64)
    avg_dl = float(np.mean(doc_lengths)) if n_docs else 1.0

    doc_freq = np.zeros(len(vocabulary), dtype=np.int32)
    for doc in tokenized_docs:
        for token in set(doc):
            if token in vocabulary:
                doc_freq[vocabulary[token]] += 1

    idf = np.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    q_tokens = tokenize_text(query)
    q_terms = [t for t in q_tokens if t in vocabulary]

    scores = np.zeros(n_docs, dtype=np.float64)
    for idx, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        freq = Counter(doc)
        dl = doc_lengths[idx]
        for term in q_terms:
            tf = freq.get(term, 0)
            if tf == 0:
                continue
            term_idx = vocabulary[term]
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (dl / avg_dl))
            scores[idx] += idf[term_idx] * (numerator / denominator)
    return scores


def build_rebuttal() -> str:
    """Return the 3-sentence rebuttal requested in Q2."""
    return (
        "Raw word frequency overvalues common words and fails to capture which terms are truly informative. "
        "TF-IDF keeps the local importance of a term inside a review while discounting terms that appear almost everywhere in the corpus. "
        "That balance is exactly why TF-IDF improves retrieval quality compared with plain counts, especially in large e-commerce text datasets."
    )


def save_outputs(
    output_dir: Path,
    ranked_reviews: pd.DataFrame,
    avg_l2_diff: float,
    electronics_word: Tuple[str, float],
    manual_metrics: Dict[str, object],
    bm25_top: pd.DataFrame,
) -> None:
    """Persist all required outputs in markdown and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    ranked_reviews.to_csv(output_dir / "q1_top5_reviews.csv", index=False)
    bm25_top.to_csv(output_dir / "bonus_bm25_top5.csv", index=False)

    summary = {
        "q1_avg_l2_difference_vs_sklearn": avg_l2_diff,
        "q1_electronics_highest_avg_tfidf_word": electronics_word[0],
        "q1_electronics_highest_avg_tfidf_score": electronics_word[1],
        "q2_metrics": manual_metrics,
        "q2_rebuttal": build_rebuttal(),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Week 07 Monday - Assignment Results",
        "",
        "## Q1",
        f"- Average L2 difference vs sklearn matrix: **{avg_l2_diff:.10f}**",
        f"- Highest average TF-IDF word in Electronics: **{electronics_word[0]}** (score: {electronics_word[1]:.8f})",
        "- Top-5 reviews for query `wireless earbuds battery life poor` are saved in `q1_top5_reviews.csv`.",
        "",
        "## Q2 (Arithmetic Steps)",
    ]
    lines.extend([f"- {step}" for step in manual_metrics["arithmetic_steps"]])
    lines.extend(
        [
            "",
            "### Why IDF(the) is low but IDF(embroidery) is high",
            "- `the` appears in many documents, so its document frequency is high and IDF shrinks toward 1 (or near 0 in non-smoothed variants).",
            "- `embroidery` appears in comparatively fewer reviews, so it gets a larger IDF and becomes more discriminative.",
            "",
            "### 3-Sentence Rebuttal",
            build_rebuttal(),
            "",
            "## Bonus - BM25",
            "- Top-5 BM25-ranked reviews are saved in `bonus_bm25_top5.csv`.",
        ]
    )
    (output_dir / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_assignment(csv_path: Path, output_dir: Path) -> None:
    """Main orchestration function for all rubric tasks."""
    df = validate_and_load_dataset(csv_path)
    texts = df["review_text"].fillna("").astype(str).tolist()

    artifacts = tfidf_from_scratch(texts)
    query_vec = vectorize_query(QUERY_TEXT, artifacts.vocabulary, artifacts.idf)
    ranked = rank_top_reviews(df, artifacts.matrix, query_vec, top_k=5)

    avg_l2_diff = compare_with_sklearn(texts, artifacts.vocabulary, artifacts.matrix)
    electronics_word = highest_avg_tfidf_word_in_electronics(df, artifacts.matrix, artifacts.vocabulary)

    manual_metrics = compute_manual_metrics(df, artifacts.tokenized_docs, target_word="fabric")

    bm25 = bm25_scores_for_query(artifacts.tokenized_docs, artifacts.vocabulary, QUERY_TEXT, k1=1.5, b=0.75)
    bm25_top_idx = np.argsort(bm25)[::-1][:5]
    bm25_top = df.iloc[bm25_top_idx].copy()
    bm25_top["bm25_score"] = bm25[bm25_top_idx]
    bm25_top = bm25_top[["review_id", "category", "subcategory", "rating", "review_text", "bm25_score"]]

    save_outputs(output_dir, ranked, avg_l2_diff, electronics_word, manual_metrics, bm25_top)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 07 Monday TF-IDF assignment solution")
    parser.add_argument(
        "--csv_path",
        type=Path,
        required=True,
        help="Path to shopsense_reviews CSV dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated outputs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_assignment(args.csv_path, args.output_dir)
