# Types of ML: Supervised, Unsupervised, Reinforcement

import pandas as pd

df = pd.DataFrame({
    "feature1": [1,2,3],
    "target": [0,1,0]
})

X = df.drop("target", axis=1)
y = df["target"]

print(X)
print(y)

# Regression predicts continuous values
# Classification predicts categorical values