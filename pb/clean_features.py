import pandas as pd

df = pd.read_csv("trial_features.csv")
print("Shape:", df.shape)
print(df.head())
print(df.isna().sum())


import pandas as pd

# 1. Load the dataset
df = pd.read_csv("trial_features.csv")
print("Original shape:", df.shape)

# 2. Drop columns with 100% NaN
df = df.dropna(axis=1, how="all")

# 3. Fill partial NaNs with column mean
df = df.fillna(df.mean(numeric_only=True))

# 4. Report remaining NaNs (if any)
print("\nMissing values after cleaning:")
print(df.isna().sum().sum())

# 5. Save the cleaned dataset
df.to_csv("trial_features_clean.csv", index=False)

print("\nCleaned dataset saved as: trial_features_clean.csv")
print("New shape:", df.shape)
print(df.head())

