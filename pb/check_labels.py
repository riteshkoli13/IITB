import pandas as pd
import random

# Load the cleaned dataset
csv_file = "trial_features_clean.csv"
df = pd.read_csv(csv_file)

print("Dataset shape:", df.shape)

# Define possible label column names
label_candidates = ['label', 'target', 'class', 'emotion']

# Find existing label-like columns
existing_labels = [col for col in label_candidates if col in df.columns]

if existing_labels:
    # Choose the column with the most unique values as the "best" label
    label_col = max(existing_labels, key=lambda c: df[c].nunique())
    print(f"Found label-like columns: {existing_labels}")
    print(f"Selected '{label_col}' as the best label column (most unique values)")
else:
    # No label-like column found → add dummy labels
    label_col = 'label'
    print("No label-like column found! Adding a dummy 'label' column.")
    possible_labels = ["happy", "angry", "neutral"]
    df[label_col] = [random.choice(possible_labels) for _ in range(len(df))]

# Print unique labels
print("Unique labels:", df[label_col].unique())

# Optional: show first 5 rows
print("\nFirst 5 rows of dataset:")
print(df.head())

# Save the updated dataset
df.to_csv("trial_features_with_labels.csv", index=False)
print("\nUpdated dataset saved as 'trial_features_with_labels.csv'")
