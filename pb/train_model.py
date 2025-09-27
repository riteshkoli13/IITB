import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import joblib

# ---------------------------
# Load dataset
# ---------------------------
csv_file = "trial_features_with_labels.csv"
df = pd.read_csv(csv_file)
print("Dataset shape:", df.shape)

# ---------------------------
# Specify label column
# ---------------------------
label_column = "label"
print(f"Using label column: '{label_column}'")

# ---------------------------
# Features and labels
# ---------------------------
X = df.drop(columns=[label_column])
X = X.select_dtypes(include=['float64', 'int64'])  # numeric features only
y = df[label_column]

# ---------------------------
# Clean X: replace NaN/inf/large values
# ---------------------------
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)
X = X.clip(-1e6, 1e6)

# ---------------------------
# Encode labels
# ---------------------------
le = LabelEncoder()
y = le.fit_transform(y)
print("\nLabel mapping:")
for idx, class_name in enumerate(le.classes_):
    print(f"{class_name} -> {idx}")

# ---------------------------
# Feature scaling
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# PCA for dimensionality reduction
# ---------------------------
# Keep components that explain 95% variance
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"\nReduced features from {X.shape[1]} -> {X_pca.shape[1]} via PCA")

# ---------------------------
# Model: Random Forest
# ---------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)

# ---------------------------
# Cross-validation
# ---------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_pca, y, cv=cv)
print("\nCross-validation scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# ---------------------------
# Fit model on entire dataset
# ---------------------------
model.fit(X_pca, y)

# ---------------------------
# Save model, scaler, PCA, and label encoder
# ---------------------------
joblib.dump(model, "emotion_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(pca, "pca.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\nModel, scaler, PCA, and label encoder saved successfully!")
