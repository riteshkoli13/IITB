import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import joblib

# ---------------------------
# Load trained objects
# ---------------------------
model = joblib.load("emotion_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
le = joblib.load("label_encoder.pkl")

# ---------------------------
# Function to select CSV and predict
# ---------------------------
def predict_csv():
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return
    
    try:
        df = pd.read_csv(file_path)
        # Keep numeric columns
        X = df.select_dtypes(include=['float64', 'int64'])
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(0, inplace=True)
        X = X.clip(-1e6, 1e6)

        # Preprocess and predict
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)
        y_pred = model.predict(X_pca)
        y_pred_labels = le.inverse_transform(y_pred)

        # Save predictions
        df['predicted_label'] = y_pred_labels
        save_path = file_path.replace(".csv", "_predictions.csv")
        df.to_csv(save_path, index=False)

        messagebox.showinfo("Success", f"Predictions saved to:\n{save_path}")
        print(df[['predicted_label']].head())
        
    except Exception as e:
        messagebox.showerror("Error", str(e))

# ---------------------------
# Tkinter GUI
# ---------------------------
root = tk.Tk()
root.title("Emotion Prediction")
root.geometry("400x200")

label = tk.Label(root, text="Upload CSV file for emotion prediction", font=("Arial", 12))
label.pack(pady=20)

upload_button = tk.Button(root, text="Select CSV and Predict", command=predict_csv, font=("Arial", 12))
upload_button.pack(pady=20)

root.mainloop()
