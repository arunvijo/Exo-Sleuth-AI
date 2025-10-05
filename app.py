import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

# This script demonstrates a more complete and polished version of the Streamlit app.
# It uses enhanced mock data and models to simulate the full functionality for the GitHub repo.

# --- MOCK DATA AND MODELS ---

# Mock function to simulate loading a pre-trained model and explainer
def load_model_and_explainer():
    """Simulates loading a model and a SHAP explainer with more cases."""
    class MockModel:
        def predict_proba(self, X):
            # Simulate prediction probabilities based on a mock feature (koi_depth)
            koi_depth = X.iloc[0, 1]
            if koi_depth > 1000: # KOI-701.01
                return np.array([[0.018, 0.982]])
            elif koi_depth > 200: # KOI-456.01
                return np.array([[0.3, 0.7]]) # Represents a "Candidate"
            else: # KOI-8452.01
                return np.array([[0.991, 0.009]])

    class MockExplainer:
        def __init__(self, model):
            self.model = model
            # A base value is required for realistic SHAP plots
            self.expected_value = [0.15] 
        
        def shap_values(self, X):
            # Simulate SHAP values for each case
            koi_depth = X.iloc[0, 1]
            if koi_depth > 1000: # Corresponds to KOI-701.01
                return [np.array([[-0.5, 0.8, 0.7, 0.5, 0.2]])]
            elif koi_depth > 200: # Corresponds to KOI-456.01
                return [np.array([[-0.2, 0.6, 0.5, -0.1, 0.3]])]
            else: # Corresponds to KOI-8452.01
                return [np.array([[0.9, -0.75, -0.5, -0.3, -0.9]])]

    model = MockModel()
    explainer = MockExplainer(model)
    return model, explainer

# Expanded mock data for a more robust demonstration
mock_koi_data = {
    "KOI-701.01 (Confirmed Planet)": pd.DataFrame({
        'koi_duration': [2.95], 'koi_depth': [1080.0], 'koi_period': [11.2],
        'koi_srad': [0.95], 'koi_steff': [5800]
    }),
    "KOI-456.01 (Planetary Candidate)": pd.DataFrame({
        'koi_duration': [4.5], 'koi_depth': [850.0], 'koi_period': [32.5],
        'koi_srad': [1.1], 'koi_steff': [6050]
    }),
    "KOI-8452.01 (False Positive)": pd.DataFrame({
        'koi_duration': [1.5], 'koi_depth': [50.0], 'koi_period': [0.8],
        'koi_srad': [1.2], 'koi_steff': [6200]
    })
}
feature_names = ['Transit Duration', 'Transit Depth', 'Orbital Period', 'Stellar Radius', 'Stellar Temp']


# --- STREAMLIT APP LAYOUT ---

st.set_page_config(layout="wide", page_title="Exo-Sleuth AI")

# --- HEADER ---
with st.container():
    st.title("🛰️ Exo-Sleuth AI: The Explainable Exoplanet Hunter")
    st.markdown("""
    Welcome to the interactive demonstration for **Exo-Sleuth AI**, our project for the NASA Space Apps Challenge.
    This application showcases how we use a machine learning model to classify exoplanet candidates and, crucially, provide transparent explanations for its decisions using SHAP (Explainable AI).
    """)
    st.markdown("---")

# --- SIDEBAR ---
with st.sidebar:
    st.header("🔭 Control Panel")
    selected_koi = st.selectbox(
        "Select a Kepler Object of Interest (KOI)",
        list(mock_koi_data.keys())
    )
    st.markdown("---")
    st.header("Project Resources")
    st.markdown("[View on GitHub](https://github.com/your-username/exo-sleuth-ai)") # Replace with your link
    st.markdown("[Project Website](https://your-username.github.io/exo-sleuth-ai/)") # Replace with your link
    st.markdown("---")
    st.info("This app uses mock data to simulate the model's functionality for demonstration purposes.")


# --- MAIN PANEL ---
model, explainer = load_model_and_explainer()
input_data = mock_koi_data[selected_koi]

# --- Get Predictions ---
prediction_proba = model.predict_proba(input_data)
is_planet_proba = prediction_proba[0, 1]

# Determine label based on confidence thresholds
if is_planet_proba > 0.8:
    prediction_label = "CONFIRMED PLANET"
elif is_planet_proba > 0.5:
    prediction_label = "PLANETARY CANDIDATE"
else:
    prediction_label = "FALSE POSITIVE"

st.header(f"Analysis for: {selected_koi}")

with st.expander("Show Input Data for this Candidate"):
    st.dataframe(input_data)

col1, col2 = st.columns((2, 1.5))

with col1:
    st.subheader("📊 Transit Light Curve (Mock)")
    # Generate mock light curve data
    time = np.linspace(0, 10, 200)
    flux = np.ones_like(time)
    
    dip_magnitude = 0.0
    if prediction_label == "CONFIRMED PLANET":
        dip_magnitude = 0.0012
    elif prediction_label == "PLANETARY CANDIDATE":
        dip_magnitude = 0.0008
        
    if dip_magnitude > 0:
        dip_start, dip_end = 85, 115
        flux[dip_start:dip_end] -= dip_magnitude
        
    flux += np.random.normal(0, 0.00015, time.shape) # Add some noise
    
    fig, ax = plt.subplots()
    ax.plot(time, flux, '.', color='royalblue', markersize=4)
    ax.set_title("Relative Flux over Time")
    ax.set_xlabel("Time (Hours)")
    ax.set_ylabel("Normalized Flux")
    ax.grid(True, linestyle='--', alpha=0.6)
    st.pyplot(fig)
    
    st.subheader("🤖 AI Prediction")
    confidence = is_planet_proba if prediction_label != "FALSE POSITIVE" else (1 - is_planet_proba)
    
    if prediction_label == "CONFIRMED PLANET":
        st.success(f"**{prediction_label}** (Confidence: {confidence:.1%})")
    elif prediction_label == "PLANETARY CANDIDATE":
        st.warning(f"**{prediction_label}** (Confidence: {confidence:.1%})")
    else:
        st.error(f"**{prediction_label}** (Confidence: {confidence:.1%})")

with col2:
    st.subheader("💡 Why this prediction? (XAI Analysis)")
    st.markdown("This SHAP plot visualizes the features that influenced the model's decision. It shows the 'push and pull' of each data point on the final probability.")

    # Get SHAP values
    shap_values = explainer.shap_values(input_data)[0]

    # Create a SHAP force plot using Matplotlib
    # We use st.pyplot() to render matplotlib figures.
    fig_shap, ax_shap = plt.subplots(figsize=(8, 2.5), dpi=150)
    shap.force_plot(
        explainer.expected_value[0], 
        shap_values[0,:], 
        feature_names, 
        matplotlib=True,
        show=False,
        text_rotation=15
    )
    fig_shap.tight_layout()
    st.pyplot(fig_shap, use_container_width=True)

    st.markdown("""
    - **Base value:** The average prediction score over the entire dataset.
    - **<span style="color:red;">Features in red</span>** push the prediction **higher** (towards 'Planet').
    - **<span style-="color:blue;">Features in blue</span>** push the prediction **lower** (towards 'False Positive').
    - The size of the bar shows the magnitude of that feature's impact on this specific prediction.
    """, unsafe_allow_html=True)

