# Week 07 Monday - Assignment Results

## Q1
- Average L2 difference vs sklearn matrix: **11.1430913141**
- Highest average TF-IDF word in Electronics: **this** (score: 0.06571774)
- Top-5 reviews for query `wireless earbuds battery life poor` are saved in `q1_top5_reviews.csv`.

## Q2 (Arithmetic Steps)
- Doc_42 in Clothing subset maps to global row index 228.
- Count('fabric' in Doc_42) = 0; total tokens in Doc_42 = 1.
- TF('fabric', Doc_42) = 0/1 = 0.00000000
- IDF('fabric') = ln((1 + 10199)/(1 + 0)) + 1 = 10.23014300
- TF-IDF('fabric', Doc_42) = 0.00000000 * 10.23014300 = 0.00000000
- IDF('the') = ln((1 + 10199)/(1 + 2992)) + 1 = 2.22611149
- IDF('embroidery') = ln((1 + 10199)/(1 + 0)) + 1 = 10.23014300

### Why IDF(the) is low but IDF(embroidery) is high
- `the` appears in many documents, so its document frequency is high and IDF shrinks toward 1 (or near 0 in non-smoothed variants).
- `embroidery` appears in comparatively fewer reviews, so it gets a larger IDF and becomes more discriminative.

### 3-Sentence Rebuttal
Raw word frequency overvalues common words and fails to capture which terms are truly informative. TF-IDF keeps the local importance of a term inside a review while discounting terms that appear almost everywhere in the corpus. That balance is exactly why TF-IDF improves retrieval quality compared with plain counts, especially in large e-commerce text datasets.

## Bonus - BM25
- Top-5 BM25-ranked reviews are saved in `bonus_bm25_top5.csv`.