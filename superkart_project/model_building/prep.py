"""Data preparation: clean, engineer features, split and save train/test sets."""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "superkart_project/data/SuperKart.csv"
OUT_DIR = "superkart_project/splits"
TARGET = "Product_Store_Sales_Total"
REFERENCE_YEAR = 2026  # must match the value used in the Streamlit app

df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# --- Cleaning ---------------------------------------------------------------
df = df.drop_duplicates()
# 'reg' and 'Regular' are the same category written two ways
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})

# --- Feature engineering -----------------------------------------------------
# Product_Id starts with FD (food), DR (drink) or NC (non-consumable)
df["Product_Prefix"] = df["Product_Id"].str[:2]
df["Store_Age"] = REFERENCE_YEAR - df["Store_Establishment_Year"]

# --- Drop columns that do not generalise ------------------------------------
# Product_Id is unique per row; Store_Id is fully described by the other store
# columns; Establishment_Year is replaced by Store_Age.
df = df.drop(columns=["Product_Id", "Store_Id", "Store_Establishment_Year"])
df = df.dropna()

X = df.drop(columns=TARGET)
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

os.makedirs(OUT_DIR, exist_ok=True)
Xtrain.to_csv(f"{OUT_DIR}/Xtrain.csv", index=False)
Xtest.to_csv(f"{OUT_DIR}/Xtest.csv", index=False)
ytrain.to_csv(f"{OUT_DIR}/ytrain.csv", index=False)
ytest.to_csv(f"{OUT_DIR}/ytest.csv", index=False)

print("Features:", list(X.columns))
print(f"Xtrain {Xtrain.shape} | Xtest {Xtest.shape}")
print(f"Saved train/test splits to {OUT_DIR}/")
