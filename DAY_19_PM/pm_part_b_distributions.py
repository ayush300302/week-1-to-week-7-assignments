import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

normal_data = np.random.normal(loc=0, scale=1, size=1000)
uniform_data = np.random.uniform(low=-3, high=3, size=1000)

print("Normal Distribution:")
print("  Mean:", round(np.mean(normal_data), 4))
print("  Std Dev:", round(np.std(normal_data), 4))

print("Uniform Distribution:")
print("  Mean:", round(np.mean(uniform_data), 4))
print("  Std Dev:", round(np.std(uniform_data), 4))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(normal_data, bins=30, color='steelblue', edgecolor='black')
axes[0].set_title("Normal Distribution")
axes[0].set_xlabel("Value")
axes[0].set_ylabel("Frequency")

axes[1].hist(uniform_data, bins=30, color='coral', edgecolor='black')
axes[1].set_title("Uniform Distribution")
axes[1].set_xlabel("Value")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("pm_distributions.png")
plt.show()
print("Plot saved as pm_distributions.png")
