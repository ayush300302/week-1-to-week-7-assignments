# Interview Answers — Day 9 PM (Tuples & Sets)
**Name: Ayush Patil**

---

## Q1: Tuple Immutability Trap

```python
t = ([1, 2], [3, 4])
t[0][0] = 99
```

**Does it work?** Yes, it works without any error.

**Why?**
A tuple is immutable — meaning you cannot change *which objects it points to*. But if those objects are themselves mutable (like lists), you can still modify their internal contents.

Here `t[0]` still refers to the same list object. We are not replacing `t[0]` with a new list — we are just modifying the list it already points to. So Python allows it.

```python
t[0] = [99, 2]   # ❌ This FAILS - trying to replace the reference
t[0][0] = 99     # ✅ This WORKS - modifying the list itself
```

**What this reveals:** Tuple immutability means the *references* are fixed, not the objects being referenced. If a tuple contains mutable objects, those objects can still be changed.

---

## Q2: Duplicate Detection

**Approach:** Use two sets — one to track seen elements, one to collect duplicates. Single pass through the list = O(n).

```python
def find_duplicates(lst):
    seen = set()
    duplicates = set()
    for item in lst:
        if item in seen:
            duplicates.add(item)
        else:
            seen.add(item)
    return duplicates
```

**Test:**
```
find_duplicates([1,2,3,2,4,3,5]) → {2, 3}
find_duplicates([1,1,1])         → {1}
find_duplicates([1,2,3])         → set()
```

---

## Q3: Debug — unique_to_each

**Buggy code:**
```python
def unique_to_each(a, b):
    result = set(a) - set(b)
    return list(result)
```

**Problem:** `set(a) - set(b)` only returns elements in `a` that are NOT in `b`. It completely ignores elements in `b` that are not in `a`. So for `([1,2,3], [3,4,5])` it returns `[1,2]` and misses `[4,5]`.

**Fix:** Use `symmetric_difference` which returns elements in either set but not in both.

```python
def unique_to_each(a, b):
    result = set(a).symmetric_difference(set(b))
    return list(result)
```

**Test:**
```
unique_to_each([1,2,3], [3,4,5]) → [1, 2, 4, 5]  ✅
```
