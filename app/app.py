
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Water Quality Analyzer",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]


# ==========================================
# CUSTOM CSS - PREMIUM DARK THEME
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: #0b1120;
    color: #e2e8f0;
}

/* Main content area */
[data-testid="stMain"] {
    background: #0b1120;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Main headings */
h1 {
    color: #38bdf8 !important;
    font-weight: 800 !important;
}

h2 {
    color: #7dd3fc !important;
    font-weight: 700 !important;
}

h3 {
    color: #bae6fd !important;
    font-weight: 650 !important;
}

/* Normal text */
p, li, label {
    color: #cbd5e1;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #172554;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #1e40af;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #93c5fd !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-weight: 800 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #080f1f;
    border-right: 1px solid #1e293b;
}

/* Sidebar text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #e2e8f0 !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #e2e8f0 !important;
}

/* Text inputs */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #172033 !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}

/* Input labels */
.stNumberInput label,
.stTextInput label {
    color: #bae6fd !important;
}

/* Select boxes */
[data-baseweb="select"] > div {
    background: #172033 !important;
    color: white !important;
    border-color: #334155 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #0284c7, #2563eb);
    color: #ffffff !important;
    border: none;
    border-radius: 9px;
    width: 100%;
    min-height: 46px;
    font-weight: 700;
    transition: 0.3s;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(90deg, #0369a1, #1d4ed8);
    border: 1px solid #38bdf8;
    color: white !important;
}

/* Forms */
div[data-testid="stForm"] {
    background: #111c32;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #263b5c;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #263b5c !important;
}

/* Captions */
.stCaption {
    color: #94a3b8 !important;
}

/* Progress bar */
.stProgress > div > div > div {
    background: #0ea5e9;
}

/* Info messages */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file not found. Please save best_model.pkl first.")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("💧 Water Analyzer")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Water Prediction",
        "Model Performance",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
### Project Information

**Project:** Water Quality Prediction

**Algorithm:** Improved Random Forest

**Dataset:** Water Potability

**Framework:** Streamlit
""")

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("💧 Water Quality Analyzer")

    st.write(
        "An AI-based application for analyzing "
        "water quality measurements and predicting "
        "water potability."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "3,276")
    col2.metric("Input Features", "9")
    col3.metric("Selected Model", "Random Forest")

    st.subheader("Project Overview")

    st.markdown("""
    This application uses a trained machine learning
    model to classify water samples based on their
    physical and chemical measurements.

    **Main Features**
    - Water quality measurement input
    - Potability prediction
    - Estimated class probability
    - Model performance visualization
    - Prediction history
    - Downloadable prediction records
    """)

    st.info(
        "This is an educational machine-learning "
        "screening application, not a drinking-water "
        "safety certification system."
    )

# ==========================================
# WATER PREDICTION
# ==========================================

elif page == "Water Prediction":

    st.title("Water Potability Prediction")

    st.write(
        "Enter the nine water-quality measurements below."
    )

    st.caption(
        "Use measurements in the same units and scale "
        "as the training dataset."
    )

    with st.form("prediction_form"):

        st.subheader("Water Quality Measurements")

        col1, col2, col3 = st.columns(3)

        with col1:

            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1
            )

            hardness = st.number_input(
                "Hardness",
                min_value=0.0,
                value=200.0
            )

            solids = st.number_input(
                "Solids",
                min_value=0.0,
                value=20000.0
            )

        with col2:

            chloramines = st.number_input(
                "Chloramines",
                min_value=0.0,
                value=7.0
            )

            sulfate = st.number_input(
                "Sulfate",
                min_value=0.0,
                value=300.0
            )

            conductivity = st.number_input(
                "Conductivity",
                min_value=0.0,
                value=400.0
            )

        with col3:

            organic_carbon = st.number_input(
                "Organic Carbon",
                min_value=0.0,
                value=10.0
            )

            trihalomethanes = st.number_input(
                "Trihalomethanes",
                min_value=0.0,
                value=70.0
            )

            turbidity = st.number_input(
                "Turbidity",
                min_value=0.0,
                value=4.0
            )

        submitted = st.form_submit_button(
            "Predict Water Potability"
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                ph,
                hardness,
                solids,
                chloramines,
                sulfate,
                conductivity,
                organic_carbon,
                trihalomethanes,
                turbidity
            ]],
            columns=FEATURES
        )

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        class_index = list(model.classes_).index(1)

        probability = float(probabilities[class_index])

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.success(
                "Model Classification: POTABLE"
            )

        else:

            st.error(
                "Model Classification: NON-POTABLE"
            )

        st.metric(
            "Estimated Potable Class Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(probability)

        st.caption(
            "This probability is the model's estimated "
            "probability for class 1, not a measured "
            "probability that the water is safe."
        )

        # Save prediction history

        record = {
            "Date and Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            **input_data.iloc[0].to_dict(),
            "Prediction": (
                "Potable" if prediction == 1
                else "Non-Potable"
            ),
            "Potable Probability (%)": round(
                probability * 100, 2
            )
        }

        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append(record)

        st.warning(
            "A POTABLE prediction does not confirm "
            "that water is safe to drink. Laboratory "
            "testing is necessary before making "
            "drinking-water safety decisions."
        )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    st.write(
        "Performance of the Improved Random Forest "
        "on the held-out test dataset."
    )

    st.caption(
        "Results from the current 80:20 train-test split."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "65.00%")
    col2.metric("Potable Precision", "56.22%")
    col3.metric("Potable Recall", "47.66%")
    col4.metric("Potable F1 Score", "51.59%")

    st.divider()

    st.subheader("Model Performance Interpretation")

    st.write("""
    - Accuracy: Overall correct classifications.
    - Precision: Correct potable predictions among
      samples classified as potable.
    - Recall: Actual potable samples identified
      correctly.
    - F1-score: Balance between precision and recall.
    """)

    # Feature importance

    st.subheader("Feature Importance")

    try:

        feature_importance = (
            model.named_steps["model"].feature_importances_
        )

        importance_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": feature_importance
        }).sort_values(
            "Importance",
            ascending=False
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            ax=ax
        )

        ax.set_title("Random Forest Feature Importance")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Water Quality Feature")

        st.pyplot(fig)
        plt.close(fig)

    except (AttributeError, KeyError):
        st.warning(
            "Feature importance is unavailable "
            "for the loaded model."
        )

    st.info(
        "Feature importance indicates how the model "
        "uses features; it does not establish that "
        "a feature causes water to be safe or unsafe."
    )

# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("Prediction History")

    if (
        "history" in st.session_state
        and len(st.session_state.history) > 0
    ):

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv,
            file_name="water_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No predictions available. "
            "Visit Water Prediction to make your first prediction."
        )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About the Project")

    st.subheader(
        "Water Quality Prediction and Analysis "
        "Using Machine Learning"
    )

    st.write("""
    The project uses water quality measurements
    to predict the potability classification
    of water samples.

    **Dataset**
    Water Potability Dataset

    **Machine Learning Algorithms**
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Improved Random Forest

    **Technology Stack**
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Streamlit

    **Selected Model**
    Improved Random Forest
    """)

    st.warning(
        "The system is intended for educational and "
        "research purposes. It is not a substitute "
        "for laboratory testing or regulatory "
        "water-quality assessment."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Water Quality Prediction and Analysis | "
    "VOIS Major Project | Machine Learning"
)
