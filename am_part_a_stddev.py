import math
import numpy as np

data = [10, 20, 30, 40, 50]

mean = sum(data) / len(data)
variance = sum((x - mean) ** 2 for x in data) / len(data)
std_dev = math.sqrt(variance)

numpy_std = np.std(data)

print("Manual Standard Deviation:", std_dev)
print("NumPy Standard Deviation:", numpy_std)
print("Match:", round(std_dev, 6) == round(numpy_std, 6))
