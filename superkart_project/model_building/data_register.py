"""Data registration: validate the SuperKart CSV and print a summary."""
import sys
import pandas as pd

DATA_PATH = "superkart_project/data/SuperKart.csv"

EXPECTED_COLUMNS = [
    "Product_Id", "Product_Weight", "Product_Sugar_Content",
    "Product_Allocated_Area", "Product_Type", "Product_MRP", "Store_Id",
    "Store_Establishment_Year", "Store_Size", "Store_Location_City_Type",
    "Store_Type", "Product_Store_Sales_Total",
]

df = pd.read_csv(DATA_PATH)

missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
if missing:
    sys.exit(f"Validation FAILED. Missing columns: {missing}")
if extra:
    print(f"Warning: unexpected extra columns: {extra}")

print("Validation PASSED: all expected columns are present.")
print(f"Dataset registered from: {DATA_PATH}")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nColumn types:")
print(df.dtypes.to_string())
print("\nMissing values per column:")
print(df.isna().sum().to_string())
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print("\nNumeric summary:")
print(df.describe().T.to_string())
