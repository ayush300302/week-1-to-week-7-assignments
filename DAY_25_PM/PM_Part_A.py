import pandas as pd

data = {
    "Area": [1000, 1500, 1200],
    "Rooms": [2, 3, 2],
    "Price": [50, 70, 60]
}

df = pd.DataFrame(data)

X = df[["Area", "Rooms"]]
y = df["Price"]

print(X)
print(y)