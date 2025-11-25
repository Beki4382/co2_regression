import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model & Artifacts (Cached for performance) ---
@st.cache_resource
def load_artifacts():
    model = joblib.load('co2_regression_model.pkl')
    scaler = joblib.load('co2_scaler.pkl')
    le = joblib.load('country_encoder.pkl')
    model_features = joblib.load('model_features.pkl')
    return model, scaler, le, model_features

try:
    model, scaler, le, model_features = load_artifacts()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- 2. App Title & Description ---
st.title("🌍 CO₂ Emissions Predictor")
st.markdown("""
This app predicts a country's annual **CO₂ emissions** based on socioeconomic and energy factors.
Adjust the sliders below to see how different scenarios affect emissions.
""")

# --- 3. Sidebar Inputs ---
st.sidebar.header("Input Parameters")

# Country Selection
country_list = le.classes_
selected_country = st.sidebar.selectbox("Select Country", country_list, index=list(country_list).index("United States"))

# Year
selected_year = st.sidebar.number_input("Year", min_value=1900, max_value=2100, value=2023)

# Main Drivers
st.sidebar.subheader("Key Drivers")
population = st.sidebar.number_input("Population", min_value=0.0, value=330000000.0, format="%.0f")
gdp = st.sidebar.number_input("GDP ($)", min_value=0.0, value=23000000000000.0, format="%.0f")
energy = st.sidebar.number_input("Primary Energy Consumption (TWh)", min_value=0.0, value=25000.0)

# Optional Specific Drivers
st.sidebar.subheader("Detailed Sources (Optional)")
coal_co2 = st.sidebar.number_input("Coal CO₂ (Million Tonnes)", value=0.0)
oil_co2 = st.sidebar.number_input("Oil CO₂ (Million Tonnes)", value=0.0)
gas_co2 = st.sidebar.number_input("Gas CO₂ (Million Tonnes)", value=0.0)
cement_co2 = st.sidebar.number_input("Cement CO₂ (Million Tonnes)", value=0.0)


# --- 4. Prediction Logic ---
if st.sidebar.button("Predict Emissions", type="primary"):
    
    # Prepare Input Dictionary
    input_data = {}
    
    # Map inputs to model feature names
    input_data['OWID_CB_POPULATION'] = population
    input_data['OWID_CB_GDP'] = gdp
    input_data['OWID_CB_PRIMARY_ENERGY_CONSUMPTION'] = energy
    input_data['OWID_CB_COAL_CO2'] = coal_co2
    input_data['OWID_CB_OIL_CO2'] = oil_co2
    input_data['OWID_CB_GAS_CO2'] = gas_co2
    input_data['OWID_CB_CEMENT_CO2'] = cement_co2
    
    # Initialize full feature vector with 0.0
    model_input = {f: 0.0 for f in model_features}
    
    # Fill numeric features
    numeric_cols = [f for f in model_features if f != 'country_encoded']
    
    for f in numeric_cols:
        if f == 'decade':
            model_input[f] = (selected_year // 10) * 10
        elif f in input_data:
            model_input[f] = input_data[f]
            
    # Encode Country
    try:
        model_input['country_encoded'] = le.transform([selected_country])[0]
    except:
        model_input['country_encoded'] = 0 # Fallback
        
    # Create DataFrame
    input_df = pd.DataFrame([model_input])
    input_df = input_df[model_features] # Ensure order
    
    # Scale Numeric Features
    cols_to_scale = [c for c in model_features if c != 'country_encoded']
    input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])
    
    # Predict
    log_prediction = model.predict(input_df)[0]
    predicted_co2 = np.expm1(log_prediction)
    
    # --- 5. Display Results ---
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            label="Predicted CO₂ Emissions", 
            value=f"{predicted_co2:,.2f} Mt",
            delta="Million Tonnes"
        )
        
    with col2:
        # Simple context: Compare to global average or similar (dummy comparison for now)
        st.info(f"Prediction for **{selected_country}** in **{selected_year}**")

    # Data Visualization (Feature Inputs)
    st.subheader("Input Summary")
    input_summary = {
        "Metric": ["Population", "GDP", "Energy", "Coal CO2", "Oil CO2"],
        "Value": [f"{population:,.0f}", f"${gdp:,.0f}", f"{energy:,.0f} TWh", f"{coal_co2}", f"{oil_co2}"]
    }
    st.table(pd.DataFrame(input_summary))

