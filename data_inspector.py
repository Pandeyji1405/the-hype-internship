import pandas as pd

# Load the Excel file, skipping initial rows if necessary
# Try to find the header row
df_raw = pd.read_excel('The Hype sales sheet from JAN- SEP 2025 (1).xlsx', header=None)

# Print first 20 rows to identify data start
print("First 20 rows:")
print(df_raw.head(20))

# Assume data starts after the title row (around row 5 or so)
# Let's try loading with header at row 5 (index 4)
df = pd.read_excel('The Hype sales sheet from JAN- SEP 2025 (1).xlsx', header=4)

print("\nAfter skipping rows:")
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)
print("First 5 rows:")
print(df.head())
print("Data types:")
print(df.dtypes)
print("Non-null counts:")
print(df.count())
