# Advanced Thinking: Handling Tier-3 Pharmacy Behavior

strategy = "Use interaction features with city_tier and order_frequency_60d"

reasoning = (
"Tier-3 pharmacies order less frequently but in larger volume. "
"Adding interaction features allows the model to capture behavioral differences "
"without needing separate models."
)

print(strategy)
print(reasoning)