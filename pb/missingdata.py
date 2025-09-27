import os
import pandas as pd
import pickle

base_path = r"D:\IIT internship\STData\STData"
modalities = ["EEG", "EYE", "GSR", "TIVA"]

participants_data = {}

print("Starting data loading...\n")

for pid in range(1, 39):  # 38 participants
    folder_path = os.path.join(base_path, str(pid))
    if not os.path.exists(folder_path):
        print(f"❌ Missing folder: {folder_path}")
        continue

    participants_data[pid] = {}
    for modality in modalities:
        file_path = os.path.join(folder_path, f"{pid}_{modality}.csv")
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                participants_data[pid][modality] = df
                print(f" Loaded {file_path}, shape: {df.shape}")
            except Exception as e:
                print(f" Error reading {file_path}: {e}")
        else:
            print(f" Missing file: {file_path}")

print("\nData loading completed!")

# Save safely
if participants_data:
    with open("participants_data.pkl", "wb") as f:
        pickle.dump(participants_data, f)

    print(" All participant data saved as: participants_data.pkl")
else:
    print(" No data loaded, pickle not saved.")
