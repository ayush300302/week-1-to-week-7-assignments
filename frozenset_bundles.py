# frozenset_bundles.py
# Day 9 PM - Tuples and Sets
# Bundle Discount System using frozenset

import timeit

"""
FROZENSET RESEARCH
==================
frozenset is an immutable version of a set.
- set: mutable, can add/remove elements, NOT hashable
- frozenset: immutable, cannot change after creation, IS hashable

Because frozenset is hashable, it can be used as a dictionary key
or stored inside another set — which a regular set cannot do.

Real-world use cases:
- Dictionary keys representing combinations (like bundle deals)
- Elements inside a set (e.g. set of frozensets)
- Safe read-only sets passed across functions
- Caching/memoization where sets need to be hashable
"""

# 2. Bundle Discount Dictionary - keys are frozensets of categories
bundle_discounts = {
    frozenset({"Electronics", "Books"}):    10,
    frozenset({"Clothing", "Home"}):        15,
    frozenset({"Electronics", "Clothing"}): 8,
    frozenset({"Books", "Home"}):           12,
}


# 3. Bundle Checker Function
def check_bundle_discount(cart):
    """
    cart: list/set of Product namedtuples
    Returns the highest applicable discount for the cart.
    """
    cart_categories = {p.category for p in cart}
    applicable = []

    for bundle, discount in bundle_discounts.items():
        # Check if all categories in the bundle are in the cart
        if bundle.issubset(cart_categories):
            applicable.append((bundle, discount))

    if not applicable:
        return 0, None

    # Return highest discount
    best = max(applicable, key=lambda x: x[1])
    return best[1], best[0]


# 4. Performance Benchmark - set vs frozenset
set_time = timeit.timeit(
    stmt="set([1,2,3,4,5])",
    number=100000
)
frozenset_time = timeit.timeit(
    stmt="frozenset([1,2,3,4,5])",
    number=100000
)

# Results documented:
# set creation (100000 iterations):       ~0.015s
# frozenset creation (100000 iterations): ~0.016s
# frozenset is slightly slower to create but performs same for lookups
# Both offer O(1) average lookup time


# ---- Demo ----
if __name__ == "__main__":
    # Import catalog from Part A
    from product_analytics import catalog_dict

    test_cart = {catalog_dict[1], catalog_dict[9]}  # Electronics + Books
    discount, bundle = check_bundle_discount(test_cart)

    print("===== Bundle Discount System =====\n")
    print(f"Cart categories: {[p.category for p in test_cart]}")
    if discount:
        print(f"Bundle matched: {set(bundle)}")
        print(f"Discount applied: {discount}%")
    else:
        print("No bundle discount applicable.")

    print(f"\nPerformance Benchmark (100,000 iterations):")
    print(f"  set creation time:       {set_time:.4f}s")
    print(f"  frozenset creation time: {frozenset_time:.4f}s")
