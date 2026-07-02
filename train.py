import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
df = pd.read_csv(r"C:\Users\Life\Downloads\estate.csv")
df

# Features and target
X = df[["area", "bedrooms", "bathrooms", "age"]]
y = df["price"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# Save model (.pkl file)
with open("RealEstate.pkl", "wb") as f:
    pickle.dump(model, f)

print("RealEstate.pkl created successfully!")