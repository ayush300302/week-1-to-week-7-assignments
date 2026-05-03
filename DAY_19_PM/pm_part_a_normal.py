import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
data = np.random.normal(loc=0, scale=1, size=1000)

mean = np.mean(data)
variance = np.var(data)
std_dev = np.std(data)

print("Mean:", round(mean, 4))
print("Variance:", round(variance, 4))
print("Standard Deviation:", round(std_dev, 4))

plt.hist(data, bins=30, color='steelblue', edgecolor='black')
plt.title("Normal Distribution - 1000 Samples")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("pm_histogram.png")
plt.show()
print("Histogram saved as pm_histogram.png")
