import streamlit as st
import joblib
import numpy as np
import pandas as pd

# --------------------------
# Load the trained pipeline
# --------------------------
model = joblib.load("crop_yield_model.pkl")

# --------------------------
# Load dataset to get categories
# --------------------------
# Make sure this CSV contains all historical data used for training
data = pd.read_csv("master_dataset.csv")  

# Extract unique sorted values for dropdowns
state_options = sorted(data["state"].dropna().unique().tolist())
season_options = sorted(data["season"].dropna().unique().tolist())
crop_options = sorted(data["crop"].dropna().unique().tolist())

# --------------------------
# Feature configuration
# --------------------------
feature_labels = {
    'N': 'Nitrogen (N) - kg/ha',
    'P': 'Phosphorus (P) - kg/ha',
    'K': 'Potassium (K) - kg/ha',
    'pH': 'Soil pH',
    'avg_temp_c': 'Average Temperature (°C)',
    'avg_humidity_percent': 'Average Humidity (%)',
    'total_rainfall_mm': 'Total Rainfall (mm)',
    'pesticide': 'Pesticide Usage (kg/ha)',
    'fertilizer': 'Fertilizer Usage (kg/ha)',
    'year': 'Year',
    'state': 'State',
    'season': 'Season',
    'crop': 'Crop'
}

categorical_features = ['state', 'season', 'crop']
numeric_features = [col for col in feature_labels.keys() if col not in categorical_features]

# --------------------------
# Streamlit UI
# --------------------------
st.title("🌾 Crop Yield Prediction")

# Inputs for numeric features
numeric_inputs = {}
for col in numeric_features:
    val = st.number_input(feature_labels[col], value=np.nan)
    numeric_inputs[col] = val

# Dropdowns for categorical features
state = st.selectbox(feature_labels['state'], state_options)
season = st.selectbox(feature_labels['season'], season_options)
crop = st.selectbox(feature_labels['crop'], crop_options)

# Collect all inputs
input_data = {
    **numeric_inputs,
    'state': state,
    'season': season,
    'crop': crop
}

# --------------------------
# Prediction
# --------------------------
if st.button("Predict Yield"):
    try:
        # Create DataFrame
        input_df = pd.DataFrame([input_data], columns=feature_labels.keys())

        # Ensure NaN handling
        input_df = input_df.replace("", np.nan)

        # Predict
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted Crop Yield: {prediction:.2f} kg/ha")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
