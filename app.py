import streamlit as st
import pandas as pd
import joblib
from tensorflow import keras

st.set_page_config(page_title="Would You Have Survived the Titanic?", page_icon="🚢", layout="centered")

# ---- Load saved model + scaler (cached so this only runs once per session) ----
@st.cache_resource
def load_model():
    scaler = joblib.load("nueral_network_model/scaler.pkl")
    nn_model = keras.models.load_model("nueral_network_model/nn_model.keras")
    return scaler, nn_model

scaler, nn_model = load_model()

FEATURE_ORDER = ["Sex", "Fare", "Family_Size", "Age", "Pclass"]

st.title("🚢 Would You Have Survived the Titanic?")
st.write(
    "Enter passenger details and a neural network, trained on the Kaggle "
    "Titanic dataset, will predict whether you'd have survived."
)

st.divider()

# ---- Input form ----
col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Sex", ["Male", "Female"])
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2,
                           format_func=lambda x: f"{x} ({'1st' if x==1 else '2nd' if x==2 else '3rd'} class)")
    age = st.slider("Age", 0, 80, 30)

with col2:
    fare = st.slider("Fare Paid ($)", 0.0, 512.0, 32.0, step=0.5)
    siblings_spouses = st.number_input("Siblings / Spouses Aboard", 0, 10, 0)
    parents_children = st.number_input("Parents / Children Aboard", 0, 10, 0)

family_size = siblings_spouses + parents_children + 1
sex_encoded = 1 if sex == "Female" else 0

st.caption(f"Family size (auto-calculated): {family_size}")

st.divider()

if st.button("Predict Survival", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [[sex_encoded, fare, family_size, age, pclass]],
        columns=FEATURE_ORDER,
    )

    input_scaled = scaler.transform(input_df)
    proba = float(nn_model.predict(input_scaled, verbose=0)[0][0])
    prediction = int(proba > 0.5)

    st.subheader("Result")

    if prediction == 1:
        st.success(f"**Survived** — {proba:.0%} predicted probability of survival")
    else:
        st.error(f"**Did Not Survive** — {proba:.0%} predicted probability of survival")

    st.progress(proba)

st.divider()
st.caption(
    "Model: feedforward neural network (64 → 32 → 16 → 1), trained on the "
    "891-passenger Kaggle Titanic training set. Scored 0.7608 on Kaggle's "
    "public leaderboard. See the "
    "[full analysis and code on GitHub](https://github.com/WayneS0628/Titanic-DTvsNN)."
)