import joblib
import pandas as pd
import streamlit as st

# Keep this order identical to the order used during training.
FEATURES = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model():
    """Load the trained classifier once and reuse it across reruns."""
    return joblib.load("model.joblib")


def build_input_row(pclass: int, sex: str, age: int, fare: int) -> pd.DataFrame:
    """Build a one-row DataFrame with the exact training column order."""
    sex_encoded = 1 if sex == "female" else 0
    return pd.DataFrame([[pclass, sex_encoded, age, fare]], columns=FEATURES)


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("Would this passenger have survived?")
st.write(
    "An educational classifier trained on the Titanic passenger list. "
    "Enter a few passenger details to see the model's estimated survival probability."
)

# Inputs (sensible defaults and limits).
pclass = st.selectbox("Ticket class", options=[1, 2, 3], index=2, help="1 = 1st class, 3 = 3rd class")
sex = st.radio("Sex", options=["female", "male"], horizontal=True)
age = st.slider("Age", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid (USD)", min_value=0, max_value=500, value=30)

if st.button("Predict survival chance"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Please make sure `model.joblib` is in the same folder as `app.py`.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Please retrain and save a fresh `model.joblib`.")
        st.stop()

    try:
        row = build_input_row(pclass, sex, age, fare)
        probability = float(model.predict_proba(row)[0][1])
    except Exception:
        st.error("The input could not be processed. Please check your selections and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{probability:.0%}")
    st.caption(
        "Model: Logistic Regression trained on the public Titanic passenger dataset "
        "(features: ticket class, sex, age, fare). This is a learning exercise based on historical data, "
        "not advice or a real-world prediction."
    )

st.divider()
st.caption("Built with Streamlit + scikit-learn. Educational example only.")
