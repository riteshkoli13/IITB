import pandas as pd
import numpy as np
import joblib

# ---------------------------
# Load preprocessing objects and model
# ---------------------------
model = joblib.load("emotion_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
le = joblib.load("label_encoder.pkl")

# ---------------------------
# Load new dataset for prediction
# ---------------------------
csv_file = "trial_features_with_labels.csv"  # your existing dataset
  # replace with your CSV path
df = pd.read_csv(csv_file)
print("New dataset shape:", df.shape)

# ---------------------------
# Preprocessing
# ---------------------------
# Keep only numeric features
X = df.select_dtypes(include=['float64', 'int64'])

# Handle missing or infinite values
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)
X = X.clip(-1e6, 1e6)

# Scale features
X_scaled = scaler.transform(X)

# Apply PCA
X_pca = pca.transform(X_scaled)

# ---------------------------
# Predict emotions
# ---------------------------
y_pred = model.predict(X_pca)
y_pred_labels = le.inverse_transform(y_pred)

# ---------------------------
# Save predictions
# ---------------------------
df['predicted_label'] = y_pred_labels
df.to_csv("predictions.csv", index=False)

print("\nPredictions saved to 'predictions.csv'")
print("\nFirst 5 predictions:")
print(df[['predicted_label']].head())
