# Week 07 - Monday Assignment

This submission follows the rubric for the Week 07 daily take-home assignment on NLP Foundations (TF-IDF, retrieval, evaluation, and BM25 stretch task).

## Folder Structure

- `week07/monday/monday_solution.ipynb` - Notebook walkthrough and reproducible run flow.
- `week07/monday/src/assignment_solution.py` - Modular Python implementation.
- `week07/monday/outputs/` - Generated results (`.csv`, `.json`, `.md`).
- `week07/monday/requirements.txt` - Python dependencies.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From `week07/monday/` run:

```bash
python src/assignment_solution.py --csv_path "C:\Users\siddp\Downloads\shopsense_reviews (1).csv" --output_dir outputs
```

## Expected Output

After execution, the `outputs/` folder will contain:

- `q1_top5_reviews.csv` - Top-5 cosine similarity matches for query `wireless earbuds battery life poor`.
- `bonus_bm25_top5.csv` - Bonus BM25 top-5 results (k1=1.5, b=0.75).
- `summary.json` - Key metrics including average L2 difference vs sklearn and Q2 calculations.
- `results_summary.md` - Human-readable result report with arithmetic steps and explanations.

## Notes

- TF-IDF is implemented from scratch (no sklearn usage for construction).
- Sklearn is used only for comparison in Q1(c), as required.
- Defensive checks are included for missing files, schema mismatch, and empty input.
