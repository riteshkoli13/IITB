# inspect_events_data.py
import pandas as pd
from pathlib import Path

BASE = Path(r"D:\IIT internship\STData\STData")

def inspect_participant(pid):
    f = BASE / str(pid) / f"{pid}_externalEvents.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    return df['Data'].dropna().unique()[:200]

for pid in range(1,39):
    vals = inspect_participant(pid)
    if vals is not None and len(vals)>0:
        print(pid, "->", vals[:20])
    else:
        print(pid, "-> No Data or empty")
