nested = [[1, 2, 3], [4, 5, 6], [7, 8, 9, 10]]

flattened = [x for sublist in nested for x in sublist]
print("Flattened:", flattened)

no_evens = [x for x in flattened if x % 2 != 0]
print("After removing even numbers:", no_evens)
