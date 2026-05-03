A = [12, 23, 3, 34, 45, 56, 5]
B = [12, 1, 3, 1, 1, 2, 3, 4, 5, 3, 4]

mean_a = sum(A) / len(A)
mean_b = sum(B) / len(B)

var_a = sum((x - mean_a) ** 2 for x in A) / len(A)
var_b = sum((x - mean_b) ** 2 for x in B) / len(B)

diff_means = mean_a - mean_b

print("Group A:")
print("  Mean:", round(mean_a, 4))
print("  Variance:", round(var_a, 4))

print("Group B:")
print("  Mean:", round(mean_b, 4))
print("  Variance:", round(var_b, 4))

print("Difference in Means (A - B):", round(diff_means, 4))
