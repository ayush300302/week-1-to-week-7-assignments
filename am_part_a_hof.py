from functools import reduce

data = [10, 20, 30, 40, 50]

mean = reduce(lambda acc, x: acc + x, data) / len(data)

sorted_data = sorted(data)
n = len(sorted_data)
mid = n // 2
median = (sorted_data[mid - 1] + sorted_data[mid]) / 2 if n % 2 == 0 else sorted_data[mid]

squared_diffs = list(map(lambda x: (x - mean) ** 2, data))
variance = reduce(lambda acc, x: acc + x, squared_diffs) / len(squared_diffs)

print("Mean:", mean)
print("Median:", median)
print("Variance:", variance)
