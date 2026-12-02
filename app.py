
from pathlib import Path
import hashlib

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# PAGE SETTINGS
# -----------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💻",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner machine learning app that "
    "reads customer support requests and predicts whether "
    "they belong to Technology, Billing, or Account Access."
)

st.divider()


# -----------------------------
# LOAD DATASET
# -----------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_PATH.read_bytes()
    data = pd.read_csv(DATA_PATH)

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that the CSV file is formatted correctly."
    )
    st.stop()


# -----------------------------
# VALIDATE DATASET
# -----------------------------

required_columns = ["request", "category"]

if not all(column in data.columns for column in required_columns):
    st.error(
        "Your dataset must contain these columns: "
        "request and category."
    )
    st.stop()

data = data[required_columns].copy()

if data.isnull().any().any():
    st.error(
        "Your dataset contains missing values. "
        "Please fix the CSV file and try again."
    )
    st.stop()

data["request"] = data["request"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()

if (data == "").any().any():
    st.error(
        "Your dataset contains blank requests or categories. "
        "Please fix the CSV file and try again."
    )
    st.stop()

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = data["category"].value_counts().to_dict()

if len(data) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset. HelpDesk AI requires exactly 90 requests: "
        "30 Technology, 30 Billing, and 30 Account Access."
    )
    st.stop()


# -----------------------------
# TRAIN AND EVALUATE MODEL
# -----------------------------

@st.cache_data
def train_model(csv_data):

    # Read the original CSV contents
    from io import BytesIO

    df = pd.read_csv(BytesIO(csv_data))

    X = df["request"]
    y = df["category"]

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


try:
    model, accuracy, test_examples = train_model(csv_contents)

except Exception:
    st.error(
        "The AI model could not be trained. "
        "Please check your dataset and try again."
    )
    st.stop()


# -----------------------------
# DATASET INFORMATION
# -----------------------------

st.header("Dataset Overview")

counts = data["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.write(f"**Total support requests:** {len(data)}")

st.divider()


# -----------------------------
# MODEL PERFORMANCE
# -----------------------------

st.header("AI Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

col2.metric(
    "Test Examples",
    test_examples
)

st.info(
    "Accuracy measures how often the model correctly classified "
    "the fictional test examples. It does not measure confidence "
    "in an individual prediction."
)

st.divider()


# -----------------------------
# CLASSIFY SUPPORT REQUEST
# -----------------------------

st.header("Classify a Support Request")

st.write(
    "Enter a customer support request below. "
    "The AI will predict which department should handle it."
)

user_request = st.text_area(
    "Enter a support request:",
    height=160,
    placeholder="Example: My computer keeps freezing when I open applications..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)

        st.write(
            f"This request was classified as **{prediction}**."
        )


st.divider()


# -----------------------------
# EXAMPLE REQUESTS
# -----------------------------

st.header("Example Support Requests")

st.write("Try entering one of these examples into the text box.")

st.markdown("""
**Technology**

"My laptop freezes whenever I open several applications."

**Billing**

"I was charged twice for the same monthly subscription."

**Account Access**

"I forgot my password and cannot sign in to my account."
""")


st.divider()


# -----------------------------
# HOW IT WORKS
# -----------------------------

st.header("How It Works")

st.markdown("""
1. **Dataset:** The app loads 90 fictional customer support requests from tickets.csv.

2. **Data Splitting:** The dataset is divided into 80% training data and 20% testing data.

3. **TF-IDF:** The AI converts words from support requests into numerical features.

4. **Logistic Regression:** The model learns patterns from the training examples.

5. **Prediction:** The trained model predicts whether a new request belongs to Technology, Billing, or Account Access.

6. **Evaluation:** Test accuracy measures how well the model classifies the fictional testing examples.
""")


# -----------------------------
# IMPORTANT DISCLAIMER
# -----------------------------

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.caption("HelpDesk AI | Beginner Machine Learning Project")
