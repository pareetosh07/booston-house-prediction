import streamlit as st
import pandas as pd
import numpy as np
from groq import Groq

# --- 1. Mock Pipeline Setup ---
class MockPipeline:
    def predict(self, df):
        return np.array([
            df['RM'].values[0] * 50
            - df['LSTAT'].values[0] * 2
            + 100
        ])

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

img_url = "https://user-images.githubusercontent.com/49127037/138058027-a9d85497-8bbb-4385-b313-1b0dca7e3dbb.png"

st.image(
    img_url,
    caption="Reference App Dashboard Layout",
    use_container_width=True
)

st.write("")


# --- 4. UI Layout Grid ---
col1, col2 = st.columns(2)

with col1:

    with st.container(border=True):

        crim = st.number_input(
            "CRIM",
            value=0.00632,
            format="%.5f"
        )

        zn = st.number_input(
            "ZN",
            value=18.0
        )

        indus = st.number_input(
            "INDUS",
            value=2.31
        )

        chas = st.selectbox(
            "CHAS",
            [0, 1]
        )

        nox = st.number_input(
            "NOX",
            value=0.538,
            format="%.3f"
        )

        rm = st.number_input(
            "RM",
            value=6.575,
            format="%.3f"
        )

        age = st.number_input(
            "AGE",
            value=65.2
        )


with col2:

    with st.container(border=True):

        dis = st.number_input(
            "DIS",
            value=4.09,
            format="%.2f"
        )

        rad = st.number_input(
            "RAD",
            value=1
        )

        tax = st.number_input(
            "TAX",
            value=296
        )

        ptratio = st.number_input(
            "PTRATIO",
            value=15.3
        )

        b = st.number_input(
            "B",
            value=396.9
        )

        lstat = st.number_input(
            "LSTAT",
            value=4.98
        )


st.write("")


# --- 5. Prediction Logic ---
if st.button("Predict Price"):

    sample = pd.DataFrame([{
        "CRIM": crim,
        "ZN": zn,
        "INDUS": indus,
        "CHAS": chas,
        "NOX": nox,
        "RM": rm,
        "AGE": age,
        "DIS": dis,
        "RAD": rad,
        "TAX": tax,
        "PTRATIO": ptratio,
        "B": b,
        "LSTAT": lstat
    }])

    prediction = pipe.predict(sample)

    st.markdown(f"""
        <div style="
            background-color: #eef5fa;
            border-left: 5px solid #b8d5ec;
            padding: 15px;
            border-radius: 6px;
            margin-top: 20px;
        ">
            <p style="
                margin: 0;
                font-size: 18px;
                color: #2c4a5e;
                font-weight: bold;
            ">
                Predicted House Price: ${prediction[0]:,.2f}
            </p>
        </div>
    """, unsafe_allow_html=True)


# ============================================================
# 6. GROQ REAL ESTATE AI CHATBOT
# ============================================================

st.markdown("---")

st.header("🤖 Real Estate AI Assistant")

groq_api_key = st.text_input(
    "Enter Groq API Key",
    type="password"
)


# --- 7. Initialize Chat History ---
if "chat_messages" not in st.session_state:

    st.session_state.chat_messages = []


# --- 8. Display Previous Messages ---
for message in st.session_state.chat_messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# --- 9. Chat Input ---
user_question = st.chat_input(
    "Ask anything about real estate..."
)


# --- 10. Generate AI Response ---
if user_question:

    if not groq_api_key:

        st.warning(
            "Please enter your Groq API key first."
        )

    else:

        # Create Groq Client
        client = Groq(
            api_key=groq_api_key
        )


        # Save User Message
        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_question
        })


        # Display User Message
        with st.chat_message("user"):

            st.write(user_question)


        # Real Estate AI Instructions
        messages = [

            {
                "role": "system",
                "content": """
                You are a professional Real Estate AI Assistant.

                Your main purpose is to answer questions about:

                1. Real estate
                2. Buying properties
                3. Selling properties
                4. House prices
                5. Property investment
                6. Rental properties
                7. Property valuation
                8. Real estate market trends
                9. Mortgages and home loans
                10. Factors affecting property prices
                11. Location and property decisions

                Give answers in simple and easy-to-understand language.

                Provide practical explanations and useful suggestions.

                If the user asks a question unrelated to real estate,
                politely explain that you specialize in real estate topics.

                Do not claim to provide guaranteed financial or investment advice.
                """
            }

        ]


        # Add Chat History
        messages.extend(
            st.session_state.chat_messages
        )


        # Send Request to Groq
        response = client.chat.completions.create(

            model="llama-3.3-70b-versatile",

            messages=messages

        )


        # Get AI Answer
        answer = response.choices[0].message.content


        # Save AI Response
        st.session_state.chat_messages.append({

            "role": "assistant",

            "content": answer

        })


        # Display AI Response
        with st.chat_message("assistant"):

            st.write(answer)