import math

def two_sample_t_test(sample1, sample2):
    n1 = len(sample1)
    n2 = len(sample2)

    mean1 = sum(sample1) / n1
    mean2 = sum(sample2) / n2

    var1 = sum((x - mean1) ** 2 for x in sample1) / (n1 - 1)
    var2 = sum((x - mean2) ** 2 for x in sample2) / (n2 - 1)

    se = math.sqrt(var1 / n1 + var2 / n2)
    t_stat = (mean1 - mean2) / se

    df = n1 + n2 - 2

    print("Sample 1 Mean:", round(mean1, 4))
    print("Sample 2 Mean:", round(mean2, 4))
    print("Sample 1 Variance:", round(var1, 4))
    print("Sample 2 Variance:", round(var2, 4))
    print("T-Statistic:", round(t_stat, 4))
    print("Degrees of Freedom:", df)
    print()
    if abs(t_stat) > 2.0:
        print("Result: The two samples are significantly different (reject null hypothesis).")
    else:
        print("Result: No significant difference found (fail to reject null hypothesis).")

A = [12, 23, 3, 34, 45, 56, 5]
B = [12, 1, 3, 1, 1, 2, 3, 4, 5, 3, 4]

two_sample_t_test(A, B)
