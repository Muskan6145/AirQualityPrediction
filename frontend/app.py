import os
import sys
import streamlit as st
import pandas as pd
import joblib

# Add the 'src' folder to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_PATH = os.path.join(PROJECT_ROOT, 'src')
sys.path.append(SRC_PATH)

# Import your modules
from preprocess import load_and_clean_data
from alert_system import alert_system

# Load model
model_path = os.path.join(PROJECT_ROOT, 'model', 'air_quality_model.pkl')
model = joblib.load(model_path)

# ----- CSS Styling -----
st.markdown("""
    <style>
    .stApp {
        background-color: #f0f4f8;
    }
    .header-style {
        color: #0d3b66;
        text-align: center;
        font-family: 'Helvetica', sans-serif;
    }
    .alert-box {
        background-color: #ffcccb;
        padding: 15px;
        border-radius: 10px;
        font-weight: bold;
    }
    .good-air {
        background-color: #c8e6c9;
        padding: 12px;
        border-radius: 8px;
    }
    .poor-air {
        background-color: #ffcccb;
        padding: 12px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# ----- Header -----
st.markdown('<h1 class="header-style">🌿 Air Quality Prediction & Alert System 🌿</h1>', unsafe_allow_html=True)

# ----- File Uploader -----
uploaded_file = st.file_uploader("Upload your air quality CSV file", type="csv")

if uploaded_file:
    df = load_and_clean_data(uploaded_file)
    st.subheader("Data Preview:")
    st.dataframe(df.head())
    
    if st.button("Predict & Alert"):
        input_data = df.drop(columns=['CO(GT)']).tail(1)
        result = alert_system(input_data)
        st.markdown(f'<div class="alert-box">{result}</div>', unsafe_allow_html=True)

# ----- About Section -----
st.markdown("---")
st.subheader("About This App")
st.markdown("""
This **Air Quality Prediction & Alert System** predicts air quality based on sensor data.

**Features:**
- Upload your CSV file containing air quality parameters.
- Predict the **CO (Carbon Monoxide) level**.
- Receive alerts if air quality is poor.

**Advantages of Good Air Quality:**
<div class="good-air">
- Promotes better lung and heart health.<br>
- Improves concentration, energy, and mood.<br>
- Reduces risks of respiratory diseases.<br>
- Enhances outdoor activity enjoyment.
</div>

**Disadvantages of Poor Air Quality:**
<div class="poor-air">
- Causes respiratory issues like asthma, bronchitis.<br>
- May lead to heart diseases and stroke.<br>
- Reduces physical and mental performance.<br>
- Can cause long-term health complications and fatigue.
</div>

Developed using **Python, Streamlit, and Machine Learning**.
""", unsafe_allow_html=True)
