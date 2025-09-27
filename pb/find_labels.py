# find_labels.py
import os, pandas as pd
from pathlib import Path

BASE = Path(r"D:\IIT internship\STData\STData")   # adjust if needed
keywords = ["correct","accuracy","response","rt","reaction","answer","key","score","iscorrect","outcome"]

hits = []
for p in sorted([d for d in BASE.iterdir() if d.is_dir()], key=lambda x:int(x.name)):
    for f in p.iterdir():
        if not f.is_file(): continue
        try:
            if f.suffix.lower() in [".csv"]:
                df = pd.read_csv(f, nrows=200)   # read small chunk
            elif f.suffix.lower() in [".xls", ".xlsx"]:
                df = pd.read_excel(f, engine="openpyxl", nrows=200)
            else:
                continue
            for col in df.columns:
                low = col.lower()
                if any(k in low for k in keywords):
                    sample = df[col].dropna().unique()[:10].tolist()
                    hits.append((p.name, f.name, col, sample))
        except Exception as e:
            # ignore reading errors
            pass

print("Possible label columns found (participant, file, column, sample_values):\n")
for h in hits:
    print(h)
if not hits:
    print("No obvious label columns found by keyword. Next candidate: check 'Data' or similar columns in externalEvents.")
