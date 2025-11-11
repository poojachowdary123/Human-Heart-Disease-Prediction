import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from project_utils import load_artifacts, predict_from_dataframe, load_dataset, get_feature_target, transform, compare_models


st.set_page_config(page_title="Heart Disease Prediction", layout="wide")
st.title("Heart Disease Prediction – DNN + Explainability (SHAP, LIME)")


@st.cache_resource
def _load():
    return load_artifacts("models")


model, preprocessor, feature_names = _load()


def render_input_form():
    st.subheader("Manual Input")
    c1, c2, c3 = st.columns(3)
    with c1:
        Age = st.number_input("Age", min_value=18, max_value=100, value=50)
        RestingBP = st.number_input("RestingBP", min_value=0, max_value=300, value=130)
        Cholesterol = st.number_input("Cholesterol", min_value=0, max_value=700, value=240)
        FastingBS = st.selectbox("FastingBS", [0, 1], index=0)
    with c2:
        MaxHR = st.number_input("MaxHR", min_value=0, max_value=250, value=150)
        Oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, value=1.0, step=0.1)
        Sex = st.selectbox("Sex", ["M", "F"], index=0)
        ExerciseAngina = st.selectbox("ExerciseAngina", ["N", "Y"], index=0)
    with c3:
        ChestPainType = st.selectbox("ChestPainType", ["TA", "ATA", "NAP", "ASY"], index=1)
        RestingECG = st.selectbox("RestingECG", ["Normal", "LVH", "ST"], index=0)
        ST_Slope = st.selectbox("ST_Slope", ["Up", "Flat", "Down"], index=1)

    row = {
        "Age": Age,
        "Sex": Sex,
        "ChestPainType": ChestPainType,
        "RestingBP": RestingBP,
        "Cholesterol": Cholesterol,
        "FastingBS": FastingBS,
        "RestingECG": RestingECG,
        "MaxHR": MaxHR,
        "ExerciseAngina": ExerciseAngina,
        "Oldpeak": Oldpeak,
        "ST_Slope": ST_Slope,
    }
    return pd.DataFrame([row])


tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch (CSV Upload)", "Model Comparison"])

with tab1:
    df_input = render_input_form()
    if st.button("Predict"):
        proba = predict_from_dataframe(model, preprocessor, df_input)[0]
        st.metric("Probability of Heart Disease", f"{proba:.3f}")

        # Actionable feedback & precautions (not medical advice)
        if proba >= 0.5:
            st.warning("Higher risk predicted. Consider taking the following precautions:")
            st.markdown(
                "- Schedule a medical consultation for evaluation.\n"
                "- Discuss lipid profile, blood pressure control, and diabetes screening.\n"
                "- Adopt heart-healthy diet (DASH/Mediterranean), reduce salt and trans fats.\n"
                "- Aim for 150+ minutes/week of moderate aerobic activity, as advised by a doctor.\n"
                "- Avoid smoking and limit alcohol; manage stress and sleep.\n"
                "- Adhere to prescribed medications; don’t start/stop drugs without a clinician."
            )
        else:
            st.success("Lower risk predicted. Maintain heart-healthy habits:")
            st.markdown(
                "- Continue balanced diet rich in fruits, veggies, whole grains, lean proteins.\n"
                "- Regular physical activity and weight management.\n"
                "- Periodic check-ups for blood pressure, cholesterol, and glucose.\n"
                "- Avoid smoking; limit alcohol; prioritize sleep and stress management."
            )

        # Optional: show SHAP/LIME explanations if available
        shap_force_path = os.path.join("outputs", "shap_force.html")
        lime_html_path = os.path.join("outputs", "lime_explanation.html")

        if os.path.exists(shap_force_path):
            st.subheader("SHAP Force Plot")
            html = open(shap_force_path, "r", encoding="utf-8").read()
            components.html(html, height=300, scrolling=True)
        else:
            st.info("Run: python main.py shap to generate SHAP visualizations.")

        if os.path.exists(lime_html_path):
            st.subheader("LIME Explanation")
            # Prefer simplified visualization if available
            lime_json = os.path.join("outputs", "lime_top_features.json")
            lime_bar = os.path.join("outputs", "lime_bar.png")
            if os.path.exists(lime_json):
                st.markdown("Top contributing features (LIME):")
                import json as _json
                data = _json.load(open(lime_json, "r", encoding="utf-8"))
                st.dataframe(data)
                if os.path.exists(lime_bar):
                    st.image(lime_bar, caption="LIME Feature Contributions")
                else:
                    st.caption("Bar visualization not found; showing HTML fallback below.")
            else:
                html = open(lime_html_path, "r", encoding="utf-8").read()
                components.html(html, height=600, scrolling=True)
        else:
            st.info("Run: python main.py lime to generate a LIME explanation.")

st.caption("This tool provides educational risk estimates and is not a medical diagnosis. Consult a licensed healthcare professional for clinical decisions.")

with tab2:
    st.subheader("Upload CSV with same columns as training data")
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        st.write("Preview:")
        st.dataframe(df.head())
        if st.button("Predict for CSV"):
            proba = predict_from_dataframe(model, preprocessor, df)
            st.write("Predictions (probability of disease):")
            st.dataframe(pd.DataFrame({"probability": proba}))

with tab3:
    st.subheader("Compare models by test accuracy")
    st.write("This will train Logistic Regression, Random Forest, SVC, and a DNN on the same split.")
    colA, colB = st.columns([1, 2])
    with colA:
        if st.button("Run Comparison"):
            results = compare_models(csv_path=os.path.join("data", "heart.csv"), outputs_dir="outputs")
            st.session_state["model_compare_results"] = results
    with colB:
        img_path = os.path.join("outputs", "model_comparison.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Model Comparison (Accuracy)")
        if "model_compare_results" in st.session_state:
            st.write(st.session_state["model_compare_results"]) 


