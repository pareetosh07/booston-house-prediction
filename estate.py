import streamlit as st
import pandas as pd
import numpy as np

# --- 1. Mock Pipeline Setup (Replace with your actual model) ---
class MockPipeline:
    def predict(self, df):
        return np.array([df['RM'].values[0] * 50 - df['LSTAT'].values[0] * 2 + 100])

pipe = MockPipeline()

# --- 2. Custom CSS for Faint, Attractive Theme ---
st.markdown("""
    <style>
        .stApp {
            background-color: #fcfcfc;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #fbfbfa !important;
            border: 1px solid #f0f0ee !important;
            border-radius: 12px !important;
            padding: 20px !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.02) !important;
        }
        h1, h2, h3 {
            color: #2b2b2a !important;
            font-family: 'Inter', sans-serif;
            font-weight: 600;
        }
        label div p {
            color: #5c5c5a !important;
            font-size: 14px !important;
            font-weight: 500 !important;
        }
        div.stButton > button:first-child {
            background-color: #f4f4f2 !important;
            color: #4a4a48 !important;
            border: 1px solid #e2e2df !important;
            border-radius: 6px !important;
            padding: 8px 24px !important;
        }
    </style>
""", unsafe_allow_html=True)

# --- 3. App Header & Embedded URL Image ---
st.header("🏠 Boston House Price Prediction")

# This embeds the exact reference image directly into your web app interface
img_url = "https://user-images.githubusercontent.com/49127037/138058027-a9d85497-8bbb-4385-b313-1b0dca7e3dbb.png"
st.image(img_url, caption="Reference App Dashboard Layout", use_container_width=True)

st.write("") # Spacer

# --- 4. UI Layout Grid ---
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        crim = st.number_input("CRIM", value=0.00632, format="%.5f")
        zn = st.number_input("ZN", value=18.0)
        indus = st.number_input("INDUS", value=2.31)
        chas = st.selectbox("CHAS", [0, 1])
        nox = st.number_input("NOX", value=0.538, format="%.3f")
        rm = st.number_input("RM", value=6.575, format="%.3f")
        age = st.number_input("AGE", value=65.2)

with col2:
    with st.container(border=True):
        dis = st.number_input("DIS", value=4.09, format="%.2f")
        rad = st.number_input("RAD", value=1)
        tax = st.number_input("TAX", value=296)
        ptratio = st.number_input("PTRATIO", value=15.3)
        b = st.number_input("B", value=396.9)
        lstat = st.number_input("LSTAT", value=4.98)

st.write("") 

# --- 5. Prediction Logic ---
if st.button("Predict Price"):
    sample = pd.DataFrame([{
        "CRIM": crim, "ZN": zn, "INDUS": indus, "CHAS": chas,
        "NOX": nox, "RM": rm, "AGE": age, "DIS": dis,
        "RAD": rad, "TAX": tax, "PTRATIO": ptratio, "B": b, "LSTAT": lstat
    }])

    prediction = pipe.predict(sample)

    st.markdown(f"""
        <div style="background-color: #eef5fa; border-left: 5px solid #b8d5ec; padding: 15px; border-radius: 6px; margin-top: 20px;">
            <p style="margin: 0; font-size: 18px; color: #2c4a5e; font-weight: bold;">
                Predicted House Price: ${prediction[0]:,.2f}
            </p>
        </div>
    """, unsafe_allow_html=True)