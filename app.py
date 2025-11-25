import streamlit as st
import joblib
import numpy as np

# --- Configuration ---
# Set the title and layout configuration for a clean look
st.set_page_config(
    page_title="House Price Predictor",
    layout="centered",
    initial_sidebar_state="auto"
)

# --- Load Model and Dependencies ---
try:
    # Load the Random Forest model saved in Step 1
    model = joblib.load('rf_house_model.pkl') 
except FileNotFoundError:
    st.error("Error: The model file 'rf_house_model.pkl' was not found.")
    st.stop()
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

# --- Application Title and Description ---
st.title("🏡 California House Price Predictor")
st.markdown("### Estimate the Median House Value using the Random Forest Model")
st.write("Adjust the features below to see the predicted price. Note: Price is in $100,000s.")

# --- Input Widgets (Matching the 8 features used for training) ---

# We organize inputs into two columns for a better desktop and mobile layout
col1, col2 = st.columns(2)

with col1:
    # 1. MedInc - Median Income (in $10,000s)
    income = st.slider(
        "Median Income (per 10k)", 
        min_value=0.0, max_value=15.0, value=5.0, step=0.1,
        help="Higher income usually means higher price."
    )
    # 3. AvgRooms - Average Number of Rooms
    rooms = st.number_input(
        "Avg Rooms per Household", 
        min_value=1.0, max_value=15.0, value=5.0, step=0.1
    )
    # 5. Population - Population of the block group
    population = st.number_input(
        "Block Population", 
        min_value=100, max_value=30000, value=1500, step=100
    )
    # 7. Latitude - Location (North/South)
    lat = st.number_input(
        "Latitude (32.5 to 42)", 
        min_value=32.0, max_value=42.0, value=34.0, step=0.01,
        format="%.2f"
    )

with col2:
    # 2. HouseAge - Median House Age
    house_age = st.slider(
        "Median House Age (Years)", 
        min_value=1, max_value=55, value=25, step=1
    )
    # 4. AvgBedrms - Average Number of Bedrooms
    bedrooms = st.number_input(
        "Avg Bedrooms per Household", 
        min_value=0.5, max_value=5.0, value=1.0, step=0.1
    )
    # 6. AvgOccup - Average Household Occupancy
    occupancy = st.number_input(
        "Avg Household Occupancy", 
        min_value=1.0, max_value=10.0, value=3.0, step=0.1
    )
    # 8. Longitude - Location (East/West)
    lon = st.number_input(
        "Longitude (-124 to -114)", 
        min_value=-124.0, max_value=-114.0, value=-118.0, step=0.01,
        format="%.2f"
    )

st.markdown("---")

# --- Prediction Logic ---
if st.button("PREDICT HOUSE PRICE", use_container_width=True, type="primary"):
    
    # 1. Create feature array in the exact order matching training
    features = np.array([[income, house_age, rooms, bedrooms, 
                          population, occupancy, lat, lon]])
    
    # 2. Predict the value
    prediction = model.predict(features)[0]
    
    # 3. Format and display the result
    final_price = prediction * 100000 # Convert from $100k units to actual dollars
    
    st.balloons()
    st.success(f"### Estimated Median House Value: ${final_price:,.2f}")
    st.info("This prediction is based on the trained Random Forest model from the California Housing Dataset.")

# --- Optional Footer ---
st.markdown("---")
st.caption("Machine Learning Project 1: Regression ")