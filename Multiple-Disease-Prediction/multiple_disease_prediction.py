# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 23:56:30 2025

@author: yadav
"""

import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained models
heart_model = pickle.load(open(r'D:\Final Project\sav file\heart_model.sav', 'rb'))
parkinsons_model = pickle.load(open(r'D:\Final Project\sav file\parkinsons_model.sav', 'rb'))
diabetes_model = pickle.load(open(r'D:\Final Project\sav file\diabetes_model.sav', 'rb'))
parkinsons_scaler = pickle.load(open(r'D:\Final Project\sav file\scaler.sav', 'rb'))


# Page Configuration
st.set_page_config(page_title="Multiple Disease Prediction", layout="wide")

# Custom CSS for Sidebar Styling
st.markdown(
    """
    <style>
    .stTabs [role="tab"] { 
        padding: 15px; 
        font-size: 20px;
        font-weight: bold;
        color: #2E4053;
        text-transform: uppercase;
    }
    .stTabs [role="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background-color: #2E86C1 !important;
        border-radius: 10px;
    }
    .stButton>button {
        background-color: #2E86C1;
        color: white;
        font-size: 16px;
        border-radius: 8px;
    }
    .result-text {
        font-size: 18px;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# Title
st.title("🩺 Multiple Disease Prediction System")


# Feature Information Section
with st.expander("ℹ️ Feature Information"):
    st.write("Here are the descriptions of the input features used for predictions:")
    st.markdown("""
    - **Heart Disease Features:** Age, Gender, Chest Pain Type, Blood Pressure, Cholesterol, etc.
    - **Parkinson’s Disease Features:** Vocal measurements like jitter, shimmer, noise-to-harmonics ratio, etc.
    - **Diabetes Features:** Glucose Level, Insulin Level, BMI, Age, etc.
    """)
st.write("Select a disease and enter patient details to predict.")

# Tabs for Navigation
tabs = st.tabs(["🫀 **HEART DISEASE**", "🧠 **PARKINSON'S DISEASE**", "🩸 **DIABETES**"])


# -------------------------- Heart Disease Prediction --------------------------
with tabs[0]:
    st.subheader("Heart Disease Prediction")
    
    # Input fields for Heart Disease
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Gender", ["Male", "Female"])
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=200, value=120)
        chol = st.number_input("Cholesterol Level", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    with col2:
        restecg = st.selectbox("Resting ECG Results", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise-Induced Angina", [0, 1])
        oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=1.0)
        slope = st.selectbox("Slope of the Peak Exercise ST Segment", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia Type", [0, 1, 2, 3])
   
    # Convert categorical data
    sex = 1 if sex == "Male" else 0

    # Predict Button
    if st.button("Predict Heart Disease"):
        heart_input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        heart_prediction = heart_model.predict(heart_input_data)

        if heart_prediction[0] == 1:
            st.error("❌ High risk of Heart Disease detected.", icon="⚠️")
        else:
            st.success("✅ No significant risk of Heart Disease detected.")
            
# Real-time Graphs for Heart Disease
    st.subheader("Feature Correlations")
    fig, ax = plt.subplots()
    sns.scatterplot(x=[age], y=[chol], hue=[thalach], palette="coolwarm", ax=ax)
    ax.set_title("Age vs Cholesterol with Max Heart Rate")
    st.pyplot(fig)

# -------------------------- Parkinson's Disease Prediction --------------------------
with tabs[1]:
    st.subheader("Parkinson's Disease Prediction")

    # Input fields for Parkinson's Disease
    col1, col2 = st.columns(2)
    with col1:
        fo = st.number_input("MDVP:Fo(Hz) - Fundamental Frequency (Range: 100-200 Hz)", min_value=100.0, max_value=200.0, value=150.0)
        fhi = st.number_input("MDVP:Fhi(Hz) - Maximum Fundamental Frequency (Range: 120-250 Hz)", min_value=120.0, max_value=250.0, value=200.0)
        flo = st.number_input("MDVP:Flo(Hz) - Minimum Fundamental Frequency (Range: 80-150 Hz)", min_value=80.0, max_value=150.0, value=100.0)
        jitter_percent = st.number_input("MDVP:Jitter(%) - Jitter Percentage (Range: 0.001-0.02)", min_value=0.001, max_value=0.02, value=0.005)
        jitter_abs = st.number_input("MDVP:Jitter(Abs) - Absolute Jitter (Range: 0.00001-0.0001)", min_value=0.00001, max_value=0.0001, value=0.00003)
        rap = st.number_input("MDVP:RAP - Relative Average Perturbation (Range: 0.001-0.01)", min_value=0.001, max_value=0.01, value=0.002)
        ppq = st.number_input("MDVP:PPQ - Pitch Period Perturbation Quotient (Range: 0.001-0.01)", min_value=0.001, max_value=0.01, value=0.002)
        ddp = st.number_input("Jitter:DDP - Difference of Differences of Periods (Range: 0.003-0.02)", min_value=0.003, max_value=0.02, value=0.006)
        shimmer = st.number_input("MDVP:Shimmer - Shimmer (Range: 0.02-0.05)", min_value=0.02, max_value=0.05, value=0.03)
        shimmer_db = st.number_input("MDVP:Shimmer(dB) - Shimmer in Decibels (Range: 0.2-0.5 dB)", min_value=0.2, max_value=0.5, value=0.3)
        apq3 = st.number_input("Shimmer:APQ3 - Amplitude Perturbation Quotient 3 (Range: 0.01-0.04)", min_value=0.01, max_value=0.04, value=0.02)
    
    with col2:
        apq5 = st.number_input("Shimmer:APQ5 - Amplitude Perturbation Quotient 5 (Range: 0.01-0.04)", min_value=0.01, max_value=0.04, value=0.03)
        mdvp_apq = st.number_input("MDVP:APQ - Amplitude Perturbation Quotient (Range: 0.01-0.04)", min_value=0.01, max_value=0.04, value=0.03)
        shimmer_dda = st.number_input("Shimmer:DDA - Difference of Absolute Differences (Range: 0.03-0.08)", min_value=0.03, max_value=0.08, value=0.06)
        nhr = st.number_input("NHR - Noise-to-Harmonics Ratio (Range: 0.01-0.05)", min_value=0.01, max_value=0.05, value=0.02)
        hnr = st.number_input("HNR - Harmonics-to-Noise Ratio (Range: 10-30)", min_value=10.0, max_value=30.0, value=20.0)
        rpde = st.number_input("RPDE - Recurrence Period Density Entropy (Range: 0.3-0.6)", min_value=0.3, max_value=0.6, value=0.4)
        dfa = st.number_input("DFA - Detrended Fluctuation Analysis (Range: 0.5-0.7)", min_value=0.5, max_value=0.7, value=0.6)
        spread1 = st.number_input("Spread1 - First Spread Measure (Range: -7.0 to -3.0)", min_value=-7.0, max_value=-3.0, value=-5.0)
        spread2 = st.number_input("Spread2 - Second Spread Measure (Range: 0.1-0.5)", min_value=0.1, max_value=0.5, value=0.3)
        d2 = st.number_input("D2 - Correlation Dimension (Range: 1.5-3.0)", min_value=1.5, max_value=3.0, value=2.0)
        ppe = st.number_input("PPE - Pitch Period Entropy (Range: 0.1-0.3)", min_value=0.1, max_value=0.3, value=0.2)
    

    # Predict Button
    if st.button("Predict Parkinson's Disease"):
        parkinsons_input_data = np.array([[fo, fhi, flo, jitter_percent, jitter_abs, rap, ppq, ddp, shimmer, shimmer_db,
                                           apq3, apq5, mdvp_apq, shimmer_dda, nhr, hnr, rpde, dfa, spread1, spread2, d2, ppe]])
        
        # Scale the input data
        parkinsons_scaled_data = parkinsons_scaler.transform(parkinsons_input_data)

        # Make prediction
        parkinsons_prediction = parkinsons_model.predict(parkinsons_scaled_data)

        if parkinsons_prediction[0] == 1:
            st.error("⚠️ Parkinson's Disease detected.")
        else:
            st.success("✅ No Parkinson's Disease detected.")
            
# Real-time Graphs for Parkinson's Disease
    st.subheader("Feature Correlations")
    fig, ax = plt.subplots()
    sns.scatterplot(x=[rpde], y=[dfa], hue=[ppe], palette="coolwarm", ax=ax)
    ax.set_title("RPDE vs DFA with PPE")
    st.pyplot(fig)


# -------------------------- Diabetes Prediction --------------------------
with tabs[2]:
    st.subheader("Diabetes Prediction")
    
    # Input fields for Diabetes
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=2)
        glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=80)
        skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    
    with col2:
        insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=79)
        bmi = st.number_input("Body Mass Index", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age", min_value=1, max_value=120, value=40)

    # Predict Button
    if st.button("Predict Diabetes"):
        diabetes_input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        diabetes_prediction = diabetes_model.predict(diabetes_input_data)

        if diabetes_prediction[0] == 1:
            st.error("⚠️ High risk of Diabetes detected.")
        else:
            st.success("✅ No significant risk of Diabetes detected.")
            
            
#Real-time Graphs for Diabetes Disease
    st.subheader("Feature Correlations")
    fig, ax = plt.subplots()
    sns.scatterplot(x=[glucose], y=[bmi], hue=[age], palette="coolwarm", ax=ax)
    ax.set_title("Glucose vs BMI with Age")
    st.pyplot(fig)

# Footer
st.markdown("""
---
🔍 **Note:** The predictions are based on machine learning models and should not replace professional medical advice. Please consult a doctor for confirmation.
""")
