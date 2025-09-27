import pandas as pd

# Path to one participant's external events file (adjust if needed)
file_path = r"D:\IIT internship\STData\STData\1\1_externalEvents.csv"

# Load and inspect
df = pd.read_csv(file_path)

print("Columns:", df.columns.tolist())
print("\nFirst 10 rows:\n", df.head(10))




import pandas as pd

file_path = r"D:\IIT internship\STData\STData\1\1_externalEvents.csv"
df = pd.read_csv(file_path)

# Show all unique values in potentially useful columns
for col in ["SlideEvent", "StimType", "SourceStimuliName", "Event Group", "Event Label", "Event Text"]:
    print(f"\n--- {col} ---")
    print(df[col].dropna().unique()[:50])  # show first 50 unique values



#######################################

import pandas as pd

file_path = r"D:\IIT internship\STData\STData\1\1_TIVA.csv"
df = pd.read_csv(file_path)

print("Columns:", df.columns.tolist())
print("\nFirst 10 rows:\n", df.head(10))


###########################################

import pandas as pd

file_path = r"D:\IIT internship\STData\STData\1\1_TIVA.csv"
df = pd.read_csv(file_path)

print("Columns:", df.columns.tolist())
print("\nFirst 15 rows:\n", df.head(15))


#######################################################

import pandas as pd

file_path = r"D:\IIT internship\STData\STData\1\1_DLOT.xlsx"
df = pd.read_excel(file_path)

print("Columns:", df.columns.tolist())
print("\nFirst 20 rows:\n", df.head(20))
