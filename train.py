import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("data.csv")

df.columns = df.columns.str.strip()
print(df.columns)

X = df.drop(["UserId", "Fake Or Not Category"], axis=1)
y = df["Fake Or Not Category"]

model = RandomForestClassifier()
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Done")
