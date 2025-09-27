import os
import pandas as pd

def safe_read_csv(filepath):
    encodings_to_try = ["utf-8", "latin1", "ISO-8859-1", "cp1252"]
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(
                filepath, 
                encoding=enc, 
                on_bad_lines="skip",
                low_memory=False,       # stop mixed-type warning
                dtype=str               # force everything as string
            )
            if not df.empty:
                return df
        except Exception:
            continue
    print(f"[WARNING] Could not properly read file: {filepath}")
    return None


def process_participant(participant_id, base_path):
    participant_path = os.path.join(base_path, str(participant_id))
    signals = {}

    for signal_type in ["EEG", "Eye", "GSR", "externalEvents"]:
        file_path = os.path.join(participant_path, f"{participant_id}_{signal_type}.csv")
        if os.path.exists(file_path):
            df = safe_read_csv(file_path)
            if df is not None:
                signals[signal_type] = df
            else:
                print(f"[WARNING] Empty or unreadable: {file_path}")
        else:
            print(f"[WARNING] File not found: {file_path}")

    if not signals:
        print(f"Participant {participant_id}: No data found")
    else:
        print(f"Participant {participant_id}: Loaded {list(signals.keys())}")

    return signals

def main():
    base_path = r"D:\IIT internship\STData\STData"
    participants = range(1, 39)  # adjust as per your dataset

    for pid in participants:
        process_participant(pid, base_path)

if __name__ == "__main__":
    main()