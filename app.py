import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config
st.set_page_config(page_title="CO₂ Emissions Predictor", page_icon="🌍", layout="centered")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
    }
    .result-box {
        padding: 20px;
        background-color: #f0f2f6;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Title and Description
st.title("🌍 Global CO₂ Emissions Predictor")
st.markdown("Predict a country's annual CO₂ emissions based on socioeconomic and energy indicators.")

# --- Load Models ---
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('co2_regression_model.pkl')
        scaler = joblib.load('co2_scaler.pkl')
        le = joblib.load('country_encoder.pkl')
        model_features = joblib.load('model_features.pkl')
        return model, scaler, le, model_features
    except FileNotFoundError as e:
        st.error(f"Error loading model files: {e}")
        st.stop()

model, scaler, le, model_features = load_artifacts()

# --- User Input Section ---
st.header("1. Country & Time")
col1, col2 = st.columns(2)

with col1:
    # Get list of known countries from the encoder
    country_list = list(le.classes_)
    country = st.selectbox("Select Country", country_list, index=country_list.index("United States") if "United States" in country_list else 0)

with col2:
    year = st.number_input("Year", min_value=1900, max_value=2050, value=2023, step=1)

st.header("2. Key Indicators")
st.caption("Enter values for the most important predictors. Use 0 if unknown.")

# We need to dynamically generate inputs for the features the model expects
# But to make it user-friendly, we'll group them or highlight the main ones.

# Identify numeric features
numeric_features = [f for f in model_features if f not in ['country_encoded', 'decade']]

# Dictionary to hold user inputs
user_inputs = {}

# Create input fields for top features (customize this based on your actual feature list)
# We'll use a loop but give nicer labels for common ones
col_a, col_b = st.columns(2)

# Helper to distribute inputs across columns
for i, feature in enumerate(numeric_features):
    label = feature.replace("OWID_CB_", "").replace("_", " ").title()
    
    # Assign to columns alternatively
    with (col_a if i % 2 == 0 else col_b):
        user_inputs[feature] = st.number_input(f"{label}", value=0.0, format="%.4f")

# --- Prediction Logic ---
if st.button("Predict CO₂ Emissions"):
    # 1. Prepare Input Data
    input_data = user_inputs.copy()
    
    # Add derived features
    input_data['decade'] = (year // 10) * 10
    
    # Encode Country
    try:
        input_data['country_encoded'] = le.transform([country])[0]
    except ValueError:
        input_data['country_encoded'] = 0 # Default or handle unseen
        st.warning(f"Country '{country}' was not in training data. Using default encoding.")

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Reorder columns to match training exactly
    input_df = input_df[model_features]
    
    # 2. Scale Features
    cols_to_scale = [c for c in model_features if c != 'country_encoded']
    input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])
    
    # 3. Predict
    try:
        log_prediction = model.predict(input_df)[0]
        prediction = np.expm1(log_prediction) # Reverse log transform
        
        # 4. Show Result
        st.markdown(f"""
            <div class="result-box">
                <h3>Predicted CO₂ Emissions</h3>
                <h1 style="color: #FF4B4B;">{prediction:,.2f} Million Tonnes</h1>
                <p>for {country} in {year}</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Optional: Context
        if prediction > 1000:
            st.warning("⚠️ High Emissions Warning")
        elif prediction < 10:
            st.success("✅ Low Emissions")
            
    except Exception as e:
        st.error(f"Prediction Error: {str(e)}")

# Debug info (optional, can be removed)
with st.expander("See Raw Input Data"):
    st.write(input_df if 'input_df' in locals() else "No prediction made yet.")