import statistics

data = [5, 7, 7, 8, 10, 12, 7, 15, 20, 3]

mean = sum(data) / len(data)

sorted_data = sorted(data)
n = len(sorted_data)
mid = n // 2
median = (sorted_data[mid - 1] + sorted_data[mid]) / 2 if n % 2 == 0 else sorted_data[mid]

mode = statistics.mode(data)

std_dev = (sum((x - mean) ** 2 for x in data) / n) ** 0.5
skewness = (3 * (mean - median)) / std_dev

print("Mean:", round(mean, 4))
print("Median:", median)
print("Mode:", mode)
print("Skewness:", round(skewness, 4))

if skewness > 0:
    print("Distribution is right-skewed (positive skew).")
elif skewness < 0:
    print("Distribution is left-skewed (negative skew).")
else:
    print("Distribution is symmetric.")
