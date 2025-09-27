# check_loaded.py
import pickle

# Load saved participants data
with open("participants_data.pkl", "rb") as f:
    all_data = pickle.load(f)

print(f"Total participants loaded: {len(all_data)}\n")

# Check each participant
for pid, modalities in all_data.items():
    print(f"Participant {pid}:")
    for modality, df in modalities.items():
        print(f"  {modality}: {df.shape}")
    print("-" * 40)
