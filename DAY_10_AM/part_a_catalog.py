# Day 10 - Part A: E-Commerce Product Catalog System
# Using nested dicts, defaultdict, dict comprehension, and dict methods

from collections import defaultdict

# ---- Main Catalog with 15+ products across 4 categories ----
catalog = {
    'SKU001': {'name': 'Laptop',          'price': 65000, 'category': 'electronics', 'stock': 15,  'rating': 4.5, 'tags': ['computer', 'work', 'portable']},
    'SKU002': {'name': 'Wireless Mouse',  'price': 1200,  'category': 'electronics', 'stock': 40,  'rating': 4.1, 'tags': ['computer', 'accessory']},
    'SKU003': {'name': 'USB-C Hub',       'price': 2500,  'category': 'electronics', 'stock': 0,   'rating': 3.9, 'tags': ['accessory', 'portable']},
    'SKU004': {'name': 'Bluetooth Speaker','price': 3500, 'category': 'electronics', 'stock': 20,  'rating': 4.3, 'tags': ['audio', 'portable']},
    'SKU005': {'name': 'Mechanical Keyboard','price': 4800,'category': 'electronics','stock': 10,  'rating': 4.7, 'tags': ['computer', 'work', 'accessory']},
    'SKU006': {'name': 'Cotton T-Shirt',  'price': 499,   'category': 'clothing',    'stock': 100, 'rating': 3.8, 'tags': ['casual', 'summer']},
    'SKU007': {'name': 'Denim Jeans',     'price': 1800,  'category': 'clothing',    'stock': 55,  'rating': 4.0, 'tags': ['casual', 'denim']},
    'SKU008': {'name': 'Formal Shirt',    'price': 1200,  'category': 'clothing',    'stock': 30,  'rating': 3.6, 'tags': ['formal', 'work']},
    'SKU009': {'name': 'Running Shoes',   'price': 3200,  'category': 'clothing',    'stock': 0,   'rating': 4.4, 'tags': ['sports', 'casual']},
    'SKU010': {'name': 'Python Crash Course','price': 650,'category': 'books',       'stock': 60,  'rating': 4.8, 'tags': ['programming', 'learning']},
    'SKU011': {'name': 'Atomic Habits',   'price': 450,   'category': 'books',       'stock': 75,  'rating': 4.9, 'tags': ['self-help', 'learning']},
    'SKU012': {'name': 'Deep Work',       'price': 500,   'category': 'books',       'stock': 0,   'rating': 4.6, 'tags': ['self-help', 'work']},
    'SKU013': {'name': 'Organic Honey',   'price': 350,   'category': 'food',        'stock': 200, 'rating': 4.2, 'tags': ['organic', 'sweet']},
    'SKU014': {'name': 'Dark Chocolate',  'price': 180,   'category': 'food',        'stock': 150, 'rating': 4.0, 'tags': ['sweet', 'snack']},
    'SKU015': {'name': 'Green Tea Bag',   'price': 220,   'category': 'food',        'stock': 300, 'rating': 4.3, 'tags': ['organic', 'beverage']},
    'SKU016': {'name': 'Oats Pack',       'price': 140,   'category': 'food',        'stock': 0,   'rating': 3.7, 'tags': ['healthy', 'breakfast']},
}


def search_by_tag(tag: str) -> dict:
    """Returns all products that contain the given tag.
    Uses defaultdict to group results by tag internally."""
    tag_map = defaultdict(list)
    for sku, info in catalog.items():
        for t in info.get('tags', []):
            tag_map[t].append(sku)
    
    matched_skus = tag_map.get(tag, [])
    return {sku: catalog[sku] for sku in matched_skus}


def out_of_stock() -> dict:
    """Returns products where stock == 0 using dict comprehension."""
    return {
        sku: info
        for sku, info in catalog.items()
        if info.get('stock', 0) == 0
    }


def price_range(min_price: float, max_price: float) -> dict:
    """Filters products within a given price range."""
    return {
        sku: info
        for sku, info in catalog.items()
        if min_price <= info.get('price', 0) <= max_price
    }


def category_summary() -> dict:
    """Returns count, avg price, avg rating for each category."""
    groups = defaultdict(list)
    for sku, info in catalog.items():
        cat = info.get('category', 'unknown')
        groups[cat].append(info)

    summary = {}
    for cat, products in groups.items():
        prices = [p.get('price', 0) for p in products]
        ratings = [p.get('rating', 0) for p in products]
        summary[cat] = {
            'count':      len(products),
            'avg_price':  round(sum(prices) / len(prices), 2),
            'avg_rating': round(sum(ratings) / len(ratings), 2)
        }
    return summary


def apply_discount(category: str, percent: float) -> dict:
    """Reduces prices for all products in a category by given percent.
    Returns a new catalog with updated prices (doesn't mutate original)."""
    if not (0 < percent < 100):
        raise ValueError("Percent must be between 0 and 100")
    
    factor = 1 - (percent / 100)
    return {
        sku: {**info, 'price': round(info.get('price', 0) * factor, 2)}
        if info.get('category') == category else {**info}
        for sku, info in catalog.items()
    }


def merge_catalogs(catalog1: dict, catalog2: dict) -> dict:
    """Merges two catalogs. catalog2 values win on duplicate SKUs."""
    return {**catalog1, **catalog2}


# ---- Demo / Sample Output ----
if __name__ == "__main__":
    print("=" * 55)
    print("SEARCH BY TAG: 'organic'")
    print("=" * 55)
    results = search_by_tag('organic')
    for sku, info in results.items():
        print(f"  {sku}: {info['name']} - ₹{info['price']}")

    print("\n" + "=" * 55)
    print("OUT OF STOCK PRODUCTS")
    print("=" * 55)
    for sku, info in out_of_stock().items():
        print(f"  {sku}: {info['name']} ({info['category']})")

    print("\n" + "=" * 55)
    print("PRICE RANGE: ₹200 - ₹1000")
    print("=" * 55)
    for sku, info in price_range(200, 1000).items():
        print(f"  {sku}: {info['name']} - ₹{info['price']}")

    print("\n" + "=" * 55)
    print("CATEGORY SUMMARY")
    print("=" * 55)
    for cat, stats in category_summary().items():
        print(f"  {cat}: {stats}")

    print("\n" + "=" * 55)
    print("APPLY 10% DISCOUNT TO 'books'")
    print("=" * 55)
    discounted = apply_discount('books', 10)
    for sku, info in discounted.items():
        if info['category'] == 'books':
            print(f"  {sku}: {info['name']} - ₹{info['price']}")

    print("\n" + "=" * 55)
    print("MERGE CATALOGS (catalog + extra_stock)")
    print("=" * 55)
    extra_stock = {
        'SKU017': {'name': 'Smart Watch', 'price': 8000, 'category': 'electronics',
                   'stock': 25, 'rating': 4.2, 'tags': ['wearable', 'portable']}
    }
    merged = merge_catalogs(catalog, extra_stock)
    print(f"  Original count: {len(catalog)}, After merge: {len(merged)}")
    print(f"  New product: {merged['SKU017']['name']}")
