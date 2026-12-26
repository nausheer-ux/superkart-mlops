import os
import joblib
import pandas as pd
import streamlit as st

REFERENCE_YEAR = 2026  # same value as in model_building/prep.py

# The dataset covers four stores; each has one fixed set of attributes.
STORES = {
    "OUT001": {"Store_Size": "High", "Store_Location_City_Type": "Tier 2",
               "Store_Type": "Supermarket Type1", "Established": 1987},
    "OUT002": {"Store_Size": "Small", "Store_Location_City_Type": "Tier 3",
               "Store_Type": "Food Mart", "Established": 1998},
    "OUT003": {"Store_Size": "Medium", "Store_Location_City_Type": "Tier 1",
               "Store_Type": "Departmental Store", "Established": 1999},
    "OUT004": {"Store_Size": "Medium", "Store_Location_City_Type": "Tier 2",
               "Store_Type": "Supermarket Type2", "Established": 2009},
}
PRODUCT_TYPES = [
    "Baking Goods", "Breads", "Breakfast", "Canned", "Dairy", "Frozen Foods",
    "Fruits and Vegetables", "Hard Drinks", "Health and Hygiene", "Household",
    "Meat", "Others", "Seafood", "Snack Foods", "Soft Drinks", "Starchy Foods",
]
PREFIX_LABELS = {"FD": "Food (FD)", "DR": "Drinks (DR)", "NC": "Non-consumable (NC)"}

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="SuperKart Sales Forecast", page_icon="🛒")
st.title("🛒 SuperKart Sales Forecast")
st.write("Estimate the total revenue a product will generate in a given store.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run the GitHub Actions pipeline first so "
             "it can commit best_model.joblib to this folder.")
    st.stop()
model = load_model()

st.subheader("Product")
c1, c2 = st.columns(2)
with c1:
    prefix = st.selectbox("Product category", list(PREFIX_LABELS),
                          format_func=PREFIX_LABELS.get)
    product_type = st.selectbox("Product type", PRODUCT_TYPES)
    sugar = st.selectbox("Sugar content", ["Low Sugar", "Regular", "No Sugar"])
with c2:
    weight = st.number_input("Product weight", 4.0, 22.0, 12.6, step=0.1)
    mrp = st.number_input("Product MRP", 31.0, 266.0, 147.0, step=1.0)
    area = st.number_input("Allocated display area ratio", 0.004, 0.300,
                           0.069, step=0.001, format="%.3f")

st.subheader("Store")
store_id = st.selectbox("Store", list(STORES))
store = STORES[store_id]
st.caption(f"{store['Store_Type']} | size: {store['Store_Size']} | "
           f"{store['Store_Location_City_Type']} | established {store['Established']}")

input_df = pd.DataFrame([{
    "Product_Weight": weight,
    "Product_Sugar_Content": sugar,
    "Product_Allocated_Area": area,
    "Product_Type": product_type,
    "Product_MRP": mrp,
    "Store_Size": store["Store_Size"],
    "Store_Location_City_Type": store["Store_Location_City_Type"],
    "Store_Type": store["Store_Type"],
    "Product_Prefix": prefix,
    "Store_Age": REFERENCE_YEAR - store["Established"],
}])

with st.expander("Model input (dataframe)", expanded=True):
    st.dataframe(input_df, hide_index=True)

if st.button("Predict sales", type="primary"):
    pred = float(model.predict(input_df)[0])
    st.success(f"Predicted Product_Store_Sales_Total: {pred:,.2f}")
