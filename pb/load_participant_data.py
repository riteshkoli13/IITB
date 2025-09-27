# load_participant_data.py
import os
import pandas as pd
import pickle
from pathlib import Path


BASE_PATH = Path(r"D:\IIT internship\STData\STData")
modalities = ["EEG", "EYE", "GSR", "TIVA"]

all_data = {}

print("Starting data loading...\n")


# ---------------------------
for pid in range(1, 39):  # 38 participants
    folder = BASE_PATH / str(pid)
    if not folder.exists():
        print(f" Missing folder: {folder}")
        continue

    all_data[pid] = {}
    for modality in modalities:
        csv_file = folder / f"{pid}_{modality}.csv"
        xlsx_file = folder / f"{pid}_{modality}.xlsx"

        df = None
        if csv_file.exists():
            try:
                df = pd.read_csv(csv_file, low_memory=False)  
                print(f" Loaded {csv_file}, shape: {df.shape}")
            except Exception as e:
                print(f" Error reading {csv_file}: {e}")

        elif xlsx_file.exists():
            try:
                df = pd.read_excel(xlsx_file, engine="openpyxl")
                print(f" Loaded {xlsx_file}, shape: {df.shape}")
            except Exception as e:
                print(f" Error reading {xlsx_file}: {e}")

        if df is not None:
            all_data[pid][modality] = df
        else:
            print(f" Missing data for modality {modality} in participant {pid}")

# ---------------------------
# Save pickle for faster loading
# ---------------------------
if all_data:
    with open("participants_data.pkl", "wb") as f:
        pickle.dump(all_data, f)
    print("\n Raw data loaded and saved as participants_data.pkl")
else:
    print("\n No data loaded, pickle not saved.")
