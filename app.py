# ============================================
# 🌾 AI for SDG 2: Crop Yield Prediction App
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 1. Load the trained Random Forest model
MODEL_PATH = "models/rf_yield_model.joblib"

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        st.error("❌ Model file not found! Train your model first using crop_yield_model.ipynb.")
        return None

model = load_model()

# 2. Page title and description
st.title("🌾 AI for SDG 2: Crop Yield Prediction")
st.write("""
### Powered by Machine Learning
Predict agricultural yield (tons per hectare) using environmental and soil data.

This project supports **SDG 2: Zero Hunger**, helping optimize farming and improve food security.
""")

# 3. Sidebar for navigation
mode = st.sidebar.radio("Choose Prediction Mode:", ["📊 Manual Input", "📂 Upload CSV"])

# 4. Manual Input Section
if mode == "📊 Manual Input":
    st.subheader("Enter Environmental and Soil Data")
    
    seasonal_rain = st.number_input("🌧️ Seasonal Rain (mm)", min_value=0.0, step=1.0)
    tmean = st.number_input("🌡️ Average Temperature (°C)", min_value=0.0, step=0.1)
    gdd = st.number_input("🌞 Growing Degree Days (°C·days)", min_value=0.0, step=1.0)
    ndvi_mean = st.number_input("🟢 NDVI Mean", min_value=0.0, max_value=1.0, step=0.01)
    ndvi_max = st.number_input("🟩 NDVI Max", min_value=0.0, max_value=1.0, step=0.01)
    ndvi_slope = st.number_input("📈 NDVI Slope", step=0.01)
    soil_orgc = st.number_input("🌱 Soil Organic Carbon (%)", min_value=0.0, step=0.01)
    ph = st.number_input("⚗️ Soil pH", min_value=0.0, step=0.1)
    region_label = st.number_input("📍 Region Label (0–N)", min_value=0, step=1)
    
    if st.button("🔮 Predict Yield"):
        if model:
            input_data = np.array([[seasonal_rain, tmean, gdd, ndvi_mean, ndvi_max, ndvi_slope, soil_orgc, ph, region_label]])
            prediction = model.predict(input_data)[0]
            st.success(f"🌾 Predicted Crop Yield: **{prediction:.2f} tons per hectare**")

# 5. CSV Upload Section
elif mode == "📂 Upload CSV":
    st.subheader("Upload Your Data for Batch Prediction")
    st.write("Upload a CSV file with columns matching the model features:")
    st.code("seasonal_rain, tmean, gdd, ndvi_mean, ndvi_max, ndvi_slope, soil_orgc, ph, region_label", language="plaintext")

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.dataframe(df.head())

            if model:
                preds = model.predict(df)
                df["Predicted_Yield_t_ha"] = preds
                st.success("✅ Predictions generated successfully!")
                st.dataframe(df.head())

                # Option to download results
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Predictions as CSV",
                    data=csv,
                    file_name="predicted_yields.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
