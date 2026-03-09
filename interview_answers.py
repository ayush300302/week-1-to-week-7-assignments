# interview_answers.py
# Day 9 PM - Tuples and Sets
# Part C: Coding solutions

# -----------------------------------------------
# Q2: Duplicate Detection using sets only - O(n)
# -----------------------------------------------

def find_duplicates(lst):
    seen = set()
    duplicates = set()
    for item in lst:
        if item in seen:
            duplicates.add(item)
        else:
            seen.add(item)
    return duplicates


# -----------------------------------------------
# Q3: Fix for unique_to_each
# -----------------------------------------------

# Buggy version only returns a - b (elements in a not in b)
# It misses elements in b not in a

# Fixed version uses symmetric difference
def unique_to_each(a, b):
    # symmetric_difference gives elements in either set but NOT in both
    result = set(a).symmetric_difference(set(b))
    return list(result)


# -----------------------------------------------
# Q1 Demo: Tuple immutability trap
# -----------------------------------------------
def tuple_mutability_demo():
    t = ([1, 2], [3, 4])
    print("Before:", t)
    t[0][0] = 99   # This works! The list inside is still mutable
    print("After t[0][0] = 99:", t)
    # t[0] = [99, 2]  # This would fail - can't replace the list reference


if __name__ == "__main__":
    print("=== Q1: Tuple Immutability Demo ===")
    tuple_mutability_demo()

    print("\n=== Q2: Find Duplicates ===")
    print(find_duplicates([1, 2, 3, 2, 4, 3, 5]))  # {2, 3}
    print(find_duplicates([1, 1, 1]))               # {1}
    print(find_duplicates([1, 2, 3]))               # set()

    print("\n=== Q3: Unique to Each (Fixed) ===")
    print(unique_to_each([1, 2, 3], [3, 4, 5]))    # [1, 2, 4, 5]
    print(unique_to_each([1, 2], [2, 3]))           # [1, 3]
