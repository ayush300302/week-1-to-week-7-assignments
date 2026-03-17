def compute_probability(data, event):
    total = len(data)
    event_count = data.count(event)
    return event_count / total

outcomes = ["H", "T", "H", "H", "T", "H", "T", "T", "H", "H"]

prob_heads = compute_probability(outcomes, "H")
prob_tails = compute_probability(outcomes, "T")

print("Probability of Heads:", prob_heads)
print("Probability of Tails:", prob_tails)
