import random

random.seed(42)

tosses = [random.choice(["H", "T"]) for _ in range(1000)]
heads_count = tosses.count("H")
estimated_prob = heads_count / 1000
theoretical_prob = 0.5

print("Total tosses: 1000")
print("Heads count:", heads_count)
print("Estimated probability of heads:", estimated_prob)
print("Theoretical probability:", theoretical_prob)
print("Difference:", round(abs(estimated_prob - theoretical_prob), 4))
