import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

st.title("❤️ AI-Based Heart Disease Prediction System")
st.markdown("Enter patient clinical details below")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 100, 40)

    sex = st.selectbox("Sex", ["Female", "Male"])
    # map back to numeric
    sex = 0 if sex == "Female" else 1

    cp = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic",
        ],
    )
    # mapping to numeric codes used by model
    cp_map = {
        "Typical Angina": 1,
        "Atypical Angina": 2,
        "Non-anginal Pain": 3,
        "Asymptomatic": 4,
    }
    cp = cp_map[cp]

    trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
    chol = st.number_input("Cholesterol", 100, 400, 200)

    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
    fbs = 1 if fbs == "Yes" else 0

with col2:
    restecg = st.selectbox(
        "Rest ECG",
        ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"],
    )
    restecg_map = {"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2}
    restecg = restecg_map[restecg]

    thalach = st.number_input("Max Heart Rate", 60, 220, 150)

    exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    exang = 1 if exang == "Yes" else 0

    oldpeak = st.number_input("ST Depression", 0.0, 6.0, 1.0)

    slope = st.selectbox("Slope of ST segment", ["Upsloping", "Flat", "Downsloping"])
    slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
    slope = slope_map[slope]

    ca = st.selectbox("Number of major vessels colored by flourosopy", [0,1,2,3,4])

    thal = st.selectbox("Thalassemia type", ["Normal", "Fixed defect", "Reversible defect"])
    thal_map = {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7}
    thal = thal_map[thal]

if st.button("Predict Risk"):

    input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                            restecg, thalach, exang,
                            oldpeak, slope, ca, thal]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100

    st.subheader("Result")
    st.metric("Heart Disease Probability", f"{probability:.2f}%")

    if prediction == 1:
        st.error("⚠ High Risk Detected")
    else:
        st.success("✔ Low Risk")