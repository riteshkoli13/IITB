from pathlib import Path
import pandas as pd

# Path to the main dataset folder
MAIN_FOLDER = Path(r"D:\IIT internship\STData\STData")

# List of modalities to load
modalities = ["EEG", "EYE", "GSR", "TIVA"]

# Range for participants (1 to 38)
participants = range(1, 39)

# Store loaded data
data = {}

# Track summary of file loading
summary = []

for participant in participants:
    participant_folder = MAIN_FOLDER / str(participant)
    data[participant] = {}

    for modality in modalities:
        file_xlsx = participant_folder / f"{participant}_{modality}.xlsx"
        file_csv = participant_folder / f"{participant}_{modality}.csv"

        if file_xlsx.exists():
            file_path = file_xlsx
        elif file_csv.exists():
            file_path = file_csv
        else:
            print(f"Missing file: {participant_folder}/{participant}_{modality}")
            summary.append([participant, modality, "Missing"])
            continue

        try:
            df = pd.read_excel(file_path, engine="openpyxl") if file_path.suffix == ".xlsx" else pd.read_csv(file_path)
            data[participant][modality] = df
            print(f"Loaded: {file_path}, shape: {df.shape}")
            summary.append([participant, modality, "Loaded", df.shape])
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            summary.append([participant, modality, f"Error: {e}"])

# Save summary report
summary_df = pd.DataFrame(summary, columns=["Participant", "Modality", "Status", "Shape"])
summary_df.to_csv("load_summary.csv", index=False)

# Save all loaded data as pickle for further processing
pd.to_pickle(data, "participants_data.pkl")

print("\nLoading complete! Summary saved as 'load_summary.csv'")






import os
import pandas as pd

# Paths
base_path = r"D:\IIT internship\STData\STData"  # Update if needed
output_summary = "load_summary.csv"
output_pickle = "participants_data.pkl"

# Number of participants
num_participants = 38

# Modalities to load
modalities = ["EEG", "EYE", "GSR", "TIVA"]

# To store participant-wise data
all_data = {}
summary = []

print("Starting data loading...")

for participant in range(1, num_participants + 1):
    participant_folder = os.path.join(base_path, str(participant))
    participant_data = {}

    for modality in modalities:
        file_name = f"{participant}_{modality}.xlsx"
        file_path = os.path.join(participant_folder, file_name)

        if os.path.exists(file_path):
            try:
                df = pd.read_excel(file_path, engine="openpyxl")
                participant_data[modality] = df
                summary.append({"Participant": participant, "Modality": modality, "Status": "Loaded"})
            except Exception as e:
                summary.append({"Participant": participant, "Modality": modality, "Status": f"Error: {e}"})
        else:
            summary.append({"Participant": participant, "Modality": modality, "Status": "Missing"})

    all_data[participant] = participant_data

# Save summary and data
pd.DataFrame(summary).to_csv(output_summary, index=False)
pd.to_pickle(all_data, output_pickle)

print(f"\nData loading completed!")
print(f"Summary saved as: {output_summary}")
print(f"All participant data saved as: {output_pickle}")
