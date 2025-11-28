import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# --- Configuration (Based on California Housing Dataset) ---
st.set_page_config(
    page_title="California House Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set the path to the model file
MODEL_PATH = 'rf_house_model.pkl'

# --- Model Loading ---
@st.cache_resource
def load_model():
    """Load the trained Random Forest model."""
    if not os.path.exists(MODEL_PATH):
        # Fallback for demonstration if model is not locally available
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()
        
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

# Load the model
model = load_model()

# --- Utility Function for Prediction ---
def predict_price(features):
    """Takes a list of features and returns the predicted median house value."""
    # Ensure the feature array has the correct shape for the model
    input_array = np.array(features).reshape(1, -1)

    prediction = model.predict(input_array)
    
    # Prediction is in units of $100,000, so we scale it back to USD for display
    return prediction[0] * 100000

# --- Streamlit UI Design ---
st.title("🏡 California House Price Predictor")
st.info("\n\nTip: You can type precise values or use the +/- buttons to adjust the features below to see the predicted price.\n\n Note: Price is in $100,000s. \n\n Median Income and Location are usually the most influential factors.")

st.markdown("Enter the block group details below to estimate the median house value.")


# --- Main Area: Location & Prediction ---
st.header("🏠 Property Features")

# st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    # 1. MedInc (Median Income in block group)
    med_inc = st.number_input(
        "Median Income (per 10k USD)", 
        min_value=0.5, max_value=15.0, value=3.87, step=0.1,
        help="Example: 3.5 means $35,000/year"
    )
    # 3. AvgRooms - Average Number of Rooms
    avg_rooms = st.number_input(
        "Avg Rooms per Household", 
        min_value=1.0, max_value=20.0, value=5.0, step=0.1
    )

with col2:
    
    # 2. HouseAge (Median House Age in block group)
    house_age = st.number_input(
        "Median House Age (Years)", 
        min_value=1.0, max_value=52.0, value=25.0, step=1.0
    )
        # 4. AvgBedrms - Average Number of Bedrooms
    avg_bedrms = st.number_input(
        "Avg Bedrooms per Household", 
        min_value=0.5, max_value=10.0, value=1.0, step=0.1
    )

st.subheader("Secondary  Details")
col1, col2 = st.columns(2)
   
with col1:  
    # 5. Population (Block group population)
    population = st.number_input(
        "Block Population", 
        min_value=1.0, max_value=50000.0, value=1425.0, step=10.0
    )
with col2:
    # 6. AveOccup (Average household occupancy)
    avg_occup = st.number_input(
        "Average Occupancy (People per household)", 
        min_value=0.5, max_value=20.0, value=3.0, step=0.1
    )

st.subheader("🗺️ Location Coordinates(Latitude & Longitude)")
col1, col2 = st.columns(2)
with col1:   
    # 7. Latitude
    latitude = st.number_input(
        "Latitude (North/South)", 
        min_value=32.0, max_value=42.0, value=34.05, step=0.01, format="%.2f",
        help="minimum and maximum latitudes of California are approximately 32.0 and 42.0 respectively."
    )
with col2:
    # 8. Longitude
    longitude = st.number_input(
        "Longitude (East/West)", 
        min_value=-125.0, max_value=-114.0, value=-118.25, step=0.01, format="%.2f",
        help="minimum and maximum longitudes of California are approximately -125.0 and -114.0 respectively."
    )
    
st.divider()
# --- Prediction Logic ---
if st.button("Predict Median House Price", use_container_width=True, type="primary"):
    
    # a nice celebratory effect
    st.balloons() 
    
    # Collect features in the exact order the model expects
    features_list = [
        med_inc, 
        house_age, 
        avg_rooms, 
        avg_bedrms, 
        population, 
        avg_occup, 
        latitude, 
        longitude
    ]
    
    st.markdown("---")
    # --- Advanced Feature 1: Display Input Review Table ---
    st.subheader("📝 Review of Input Features")
    feature_names = [
        "Median Income (10k USD)", "Median House Age (Years)", "Average Rooms", 
        "Average Bedrooms", "Population", "Average Occupancy", 
        "Latitude", "Longitude"
    ]
    
    input_df = pd.DataFrame(features_list, index=feature_names, columns=['Value'])
    st.dataframe(input_df.T) # Transpose for a cleaner single-row view

    # Perform the prediction
    predicted_value_usd = predict_price(features_list)

    # --- Display Results ---
    st.subheader("✅ Prediction Results")
    
    # Advanced Feature 3: Use st.metric for a professional display
    col_pred, col_inc = st.columns([2, 1])
    
    with col_pred:
        st.metric(
            label="Estimated Median House Value", 
            value=f"${predicted_value_usd:,.0f}", 
            delta=f"Income: ${med_inc * 10000:,.0f}" # Show the main driving factor
        )

    st.info("Note: The prediction is in USD. The model was trained on house prices in units of $100,000.")

    # --- Interactive Map Display ---
    st.header("📍 Predicted Location")
    
    # Added text output for accessibility
    st.write(f"**Latitude:** `{latitude:.4f}` | **Longitude:** `{longitude:.4f}`")
    
    # Create a small DataFrame for st.map
    map_data = pd.DataFrame({
        'lat': [latitude],
        'lon': [longitude]
    })
    
    # Display the interactive map
    st.map(map_data, zoom=10)
    
    st.caption("This map shows the exact block group location used for the prediction.")
    # --- Advanced Feature 2: Feature Importance Insight ---
    with st.expander("Model Insight: Why was this price predicted?"):
        st.markdown("""
            The Random Forest model relies heavily on a few key factors:
            
            1.  **Median Income (MedInc):** This is usually the strongest predictor. Higher income in a block group almost always drives the price up.
            2.  **Location (Latitude/Longitude):** Proximity to the coast (lower longitude) and major metropolitan areas heavily influences value.
            3.  **Median House Age (HouseAge):** Older homes in desirable areas often fetch higher prices due to historical value, while older homes in less desirable areas may be lower.
            
            The Random Forest Regressor was chosen because it handles these complex, non-linear interactions better than simple linear models.
        """)
