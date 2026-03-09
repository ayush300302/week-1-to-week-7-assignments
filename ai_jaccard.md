# AI Jaccard Similarity — Analysis
**Name: Ayush Patil**

---

## Step 1: Prompt Used

> "Write a Python function that calculates the Jaccard similarity between two sets of strings. Explain what Jaccard similarity is and where it is used in industry."

---

## Step 2: AI Generated Code

```python
def jaccard_similarity(set_a, set_b):
    intersection = set_a.intersection(set_b)
    union = set_a.union(set_b)
    return len(intersection) / len(union)
```

**AI Explanation (paraphrased):**
Jaccard similarity measures how similar two sets are. It is calculated as the size of intersection divided by size of union. A score of 1 means identical, 0 means no overlap.

---

## Step 3: Testing

```python
set_a = {'python', 'java', 'sql'}
set_b = {'python', 'sql', 'docker', 'aws'}

jaccard_similarity(set_a, set_b)
# intersection = {'python', 'sql'} → size 2
# union = {'python','java','sql','docker','aws'} → size 5
# Result: 2/5 = 0.4
```

**Output: 0.4** ✅ Formula is correct.

---

## Issues Found

**Edge case — empty sets:** If both sets are empty, `len(union) = 0` which causes a `ZeroDivisionError`.

```python
jaccard_similarity(set(), set())  # ❌ ZeroDivisionError
```

The AI code does not handle this.

---

## Improved Version

```python
def jaccard_similarity(set_a, set_b):
    if not set_a and not set_b:
        return 1.0  # two empty sets are considered identical
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)
```

---

## Industry Use Cases

Jaccard similarity is widely used in recommendation systems to find users with similar purchase or viewing histories — two users who bought many of the same products will have a high score. In NLP it is used for document similarity and plagiarism detection by comparing sets of words or n-grams. Search engines use it to detect near-duplicate web pages, and in bioinformatics it compares gene sets across organisms.
