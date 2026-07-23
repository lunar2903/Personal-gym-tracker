import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_excel("data/gym_recommendation.xlsx")
df.columns = df.columns.str.strip()  # Remove leading/trailing spaces

# Load trained model and label encoder
clf = joblib.load("models/fitness_goal_model.pkl")
le_goal = joblib.load("models/le_goal.pkl")

st.set_page_config(page_title="Personal Gym Tracker", layout="centered")
st.title("🏋️ Personal Gym Tracker")

# --- User Input ---
st.header("Enter Your Details")
age = st.number_input("Age", min_value=12, max_value=100, value=25)
gender = st.selectbox("Gender", ["Male","Female"])
height = st.number_input("Height (meters)", min_value=1.0, max_value=2.5, value=1.7, step=0.01)
weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70)
hypertension = st.selectbox("Hypertension", ["No","Yes"])
diabetes = st.selectbox("Diabetes", ["No","Yes"])
BMI = weight / (height * height)
level = st.selectbox("Experience Level", ["Beginner","Intermediate","Advanced"])

if st.button("Generate Personalized Plan"):

    # --- Preprocess ---
    sex_enc = 0 if gender == "Male" else 1
    level_map = {"Beginner":0, "Intermediate":1, "Advanced":2}
    level_enc = level_map[level]
    hypertension_enc = 1 if hypertension == "Yes" else 0
    diabetes_enc = 1 if diabetes == "Yes" else 0

    features = np.array([[age, sex_enc, height, weight, BMI, hypertension_enc, diabetes_enc, level_enc]])

    # --- Predict Fitness Goal ---
    pred_goal_enc = clf.predict(features)[0]
    pred_goal = le_goal.inverse_transform([pred_goal_enc])[0]

    st.subheader("✅ Predicted Fitness Goal")
    st.write(f"**{pred_goal}**")

    # --- Fetch Exercises/Diet/Recommendation ---
    plan = df[df['Fitness Goal'] == pred_goal][['Exercises', 'Diet', 'Recommendation']].iloc[0]

    st.subheader("🏋️ Suggested Exercises")
    st.write(plan['Exercises'])

    st.subheader("🥗 Suggested Diet")
    st.write(plan['Diet'])

    st.subheader("📌 Other Recommendations")
    st.write(plan['Recommendation'])
