import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- Step 1: Load true labels ---
true_df = pd.read_csv("true_labels.csv")

# --- Step 2: Load predicted labels ---
pred_df = pd.read_csv("predictions.csv")

# --- Step 3: Align labels ---
if "id" in true_df.columns and "id" in pred_df.columns:
    merged = pd.merge(true_df, pred_df, on="id")
    y_true = merged["true_label"]
    y_pred = merged["predicted_label"]
else:
    min_len = min(len(true_df), len(pred_df))
    y_true = true_df["true_label"][:min_len]
    y_pred = pred_df["predicted_label"][:min_len]

# --- Step 4: Evaluate ---
accuracy = accuracy_score(y_true, y_pred)
print(f"\n Model Accuracy: {accuracy*100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_true, y_pred, zero_division=0))

# --- Step 5: Confusion Matrix ---
cm = confusion_matrix(y_true, y_pred)
labels = sorted(list(set(y_true) | set(y_pred)))  # ensure all classes shown

print("Confusion Matrix:")
print(cm)

# --- Step 6: Plot Heatmap ---
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix Heatmap")
plt.show()
