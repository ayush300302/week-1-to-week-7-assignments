import math

def normal_pdf(x, mu=0, sigma=1):
    coefficient = 1 / (sigma * math.sqrt(2 * math.pi))
    exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
    return coefficient * math.exp(exponent)

test_values = [-2, -1, 0, 1, 2]
print("Normal PDF (mu=0, sigma=1):")
for x in test_values:
    print(f"  PDF({x}) = {round(normal_pdf(x), 6)}")
