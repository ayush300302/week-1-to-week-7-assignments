def compute_mean(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)

def compute_median(numbers):
    sorted_nums = sorted(numbers)
    n = len(sorted_nums)
    mid = n // 2
    if n % 2 == 0:
        return (sorted_nums[mid - 1] + sorted_nums[mid]) / 2
    return sorted_nums[mid]

def compute_variance(numbers):
    mean = compute_mean(numbers)
    total = 0
    for n in numbers:
        total += (n - mean) ** 2
    return total / len(numbers)

data = [10, 20, 30, 40, 50]
print("Mean:", compute_mean(data))
print("Median:", compute_median(data))
print("Variance:", compute_variance(data))
