import math

def binomial_pmf(n, p):
    pmf = {}
    for k in range(n + 1):
        comb = math.comb(n, k)
        prob = comb * (p ** k) * ((1 - p) ** (n - k))
        pmf[k] = prob
    return pmf

n = 10
p = 0.5

pmf = binomial_pmf(n, p)
total = sum(pmf.values())

print(f"Binomial PMF (n={n}, p={p}):")
for k, prob in pmf.items():
    print(f"  P(X={k}) = {round(prob, 6)}")

print(f"\nTotal Probability: {round(total, 6)}")
print("Sums to 1:", round(total, 6) == 1.0)
