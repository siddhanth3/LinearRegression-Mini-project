import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="CGPA → Package Predictor", layout="centered", initial_sidebar_state="expanded")

# --- Multicolour header ---
st.markdown(
    """
    <div style="background: linear-gradient(90deg,#ff7eb3,#65d6ff,#86efac); padding:18px; border-radius:10px">
      <h1 style="color:#042a2b; margin:0; text-align:center">CGPA → Package Predictor</h1>
      <p style="color:#042a2b; text-align:center; margin:4px 0 0">Simple linear regression model (joblib) to predict package from CGPA</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")  # spacing

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Enter CGPA")
    cgpa = st.slider("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.01, help="Select student CGPA")
    st.write("Selected CGPA:", f"{cgpa:.2f}")

    if st.button("Predict package"):
        model_path = os.path.join(os.path.dirname(__file__), "regression_model.joblb")
        if not os.path.exists(model_path):
            st.error(f"Model file not found: {model_path}")
        else:
            model = joblib.load(model_path)
            try:
                pred = model.predict(np.array([[cgpa]]))
                pred_val = float(pred.ravel()[0])
                st.markdown(
                    f"""
                    <div style="background:linear-gradient(90deg,#ffd89b,#19547b); padding:12px; border-radius:8px">
                      <h2 style="color:white; margin:0">Predicted package: <span style="font-weight:700">{pred_val:.2f}</span></h2>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                # show coefficients if available
                if hasattr(model, "coef_"):
                    coef = float(model.coef_.ravel()[0])
                    intercept = float(model.intercept_.ravel()[0]) if hasattr(model, "intercept_") else None
                    st.write("Model slope (m):", f"{coef:.4f}")
                    st.write("Model intercept (c):", f"{intercept:.4f}" if intercept is not None else "N/A")
            except Exception as e:
                st.error("Prediction failed: " + str(e))

with col2:
    st.subheader("Quick tips")
    st.info("Use the slider to change CGPA and press Predict.")
    st.success("Model loaded from regression_model.joblb (same folder).")
    st.caption("If you want nicer visuals, place 'placement.csv' in the same folder to show the data plot below.")

st.write("---")

# Optional: plot dataset and regression line if placement.csv exists
csv_path = os.path.join(os.path.dirname(__file__), "placement.csv")
if os.path.exists(csv_path):
    try:
        df = pd.read_csv(csv_path)
        if "cgpa" in df.columns and "package" in df.columns:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.scatter(df["cgpa"], df["package"], color="#ff7eb3", edgecolor="#6b2d5c", alpha=0.9, label="Data")
            # try to plot model line
            model_path = os.path.join(os.path.dirname(__file__), "regression_model.joblb")
            if os.path.exists(model_path):
                mdl = joblib.load(model_path)
                xs = np.linspace(df["cgpa"].min(), df["cgpa"].max(), 100)
                ys = mdl.predict(xs.reshape(-1, 1))
                ax.plot(xs, ys, color="#19547b", linewidth=2.2, label="Regression line")
            ax.set_xlabel("CGPA")
            ax.set_ylabel("Package")
            ax.set_title("CGPA vs Package")
            ax.grid(alpha=0.2)
            ax.legend()
            st.pyplot(fig)
        else:
            st.warning("placement.csv found but missing 'cgpa' or 'package' columns.")
    except Exception as e:
        st.error("Failed to read placement.csv: " + str(e))
else:
    st.info("Optional: place 'placement.csv' in this folder to see a CGPA vs package plot.")

# footer
st.markdown(
    """
    <div style="margin-top:18px; font-size:12px; color:#666">
      Model created with LinearRegression. App by GitHub Copilot.
    </div>
    """,
    unsafe_allow_html=True,
)