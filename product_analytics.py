# product_analytics.py
# Day 9 PM - Tuples and Sets
# E-commerce Product Analytics Tool

from collections import namedtuple

# 1. Named Tuple Definition
Product = namedtuple("Product", ["id", "name", "category", "price"])

# 2. Product Catalog - 15 products across 4 categories
catalog = [
    Product(1,  "Laptop",          "Electronics", 75000),
    Product(2,  "Smartphone",      "Electronics", 45000),
    Product(3,  "Headphones",      "Electronics", 3500),
    Product(4,  "Smartwatch",      "Electronics", 12000),
    Product(5,  "T-Shirt",         "Clothing",    799),
    Product(6,  "Jeans",           "Clothing",    1499),
    Product(7,  "Jacket",          "Clothing",    2999),
    Product(8,  "Sneakers",        "Clothing",    3200),
    Product(9,  "Python Crash Course", "Books",   599),
    Product(10, "Clean Code",      "Books",       799),
    Product(11, "Deep Work",       "Books",       499),
    Product(12, "Atomic Habits",   "Books",       450),
    Product(13, "Table Lamp",      "Home",        850),
    Product(14, "Wall Clock",      "Home",        650),
    Product(15, "Bed Sheets",      "Home",        1200),
]

# Quick lookup by id
catalog_dict = {p.id: p for p in catalog}

# 3. Customer Carts (sets of Product tuples)
customer_1_cart = {catalog_dict[1], catalog_dict[3], catalog_dict[9],  catalog_dict[13]}
customer_2_cart = {catalog_dict[1], catalog_dict[3], catalog_dict[10], catalog_dict[14]}
customer_3_cart = {catalog_dict[1], catalog_dict[3], catalog_dict[11], catalog_dict[5]}
customer_4_cart = {catalog_dict[1], catalog_dict[3], catalog_dict[12], catalog_dict[6]}
customer_5_cart = {catalog_dict[1], catalog_dict[3], catalog_dict[9],  catalog_dict[15]}

all_carts = [customer_1_cart, customer_2_cart, customer_3_cart,
             customer_4_cart, customer_5_cart]


# 4a. Bestsellers - products in ALL carts
def bestsellers():
    result = all_carts[0].copy()
    for cart in all_carts[1:]:
        result = result.intersection(cart)
    return result


# 4b. Catalog Reach - products in ANY cart
def catalog_reach():
    result = set()
    for cart in all_carts:
        result = result.union(cart)
    return result


# 4c. Exclusive Purchases - products only customer_1 bought
def exclusive_purchases():
    others = set()
    for cart in all_carts[1:]:
        others = others.union(cart)
    return customer_1_cart - others


# 5. Product Recommendation
def recommend_products(customer_cart, all_carts):
    """Suggest products other customers bought but this customer hasn't."""
    others_bought = set()
    for cart in all_carts:
        if cart != customer_cart:
            others_bought = others_bought.union(cart)
    return others_bought - customer_cart


# 6. Category Summary
def category_summary():
    categories = {p.category for p in catalog}
    return {
        cat: {p.name for p in catalog if p.category == cat}
        for cat in categories
    }


# ---- Demo ----
if __name__ == "__main__":
    print("===== Product Analytics =====\n")

    print("Bestsellers (in ALL carts):")
    for p in bestsellers():
        print(f"  - {p.name}")

    print("\nCatalog Reach (in ANY cart):")
    for p in sorted(catalog_reach(), key=lambda x: x.id):
        print(f"  - {p.name}")

    print("\nExclusive to Customer 1:")
    for p in exclusive_purchases():
        print(f"  - {p.name}")

    print("\nRecommendations for Customer 1:")
    recs = recommend_products(customer_1_cart, all_carts)
    for p in sorted(recs, key=lambda x: x.id):
        print(f"  - {p.name}")

    print("\nCategory Summary:")
    summary = category_summary()
    for cat, names in summary.items():
        print(f"  {cat}: {names}")
