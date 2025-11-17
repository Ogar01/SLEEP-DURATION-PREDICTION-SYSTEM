import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------
st.set_page_config(
    page_title="Sleep Duration Prediction System",
    page_icon="😴",
    layout="wide"
)
# ----------------------------------------------------------
# ----------------------------------------------------------
# CUSTOM CSS FOR MULTI-COLOR GRADIENT BACKGROUND
# ----------------------------------------------------------
st.markdown("""
    <style>
    /* Overall page background: blue → red → black → green */
    .stApp {
        background: linear-gradient(135deg, 
            #007BFF 0%,    /* Blue */
            #FF4C4C 30%,   /* Red */
            #000000 65%,   /* Black */
            #28A745 100%   /* Green */
        );
        background-attachment: fixed;
        color: #f0f0f0;
        font-family: "Segoe UI", sans-serif;
    }

    /* Main content container (center) */
    .block-container {
        background: rgba(255, 255, 255, 0.15);  /* subtle transparency */
        border-radius: 14px;
        padding: 1.8rem 2.4rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
        margin-bottom: 1.5rem;
        color: #ffffff;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #002244, #004d00);
        color: #ffffff;
    }

    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] label {
        color: #ffffff;
    }

    /* Headers */
    h1, h2, h3, h4 {
        color: #ffffff;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.4);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #007BFF, #FF4C4C);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6em 1em;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        background: linear-gradient(90deg, #28A745, #000000);
        transform: scale(1.03);
    }

    /* Metrics */
    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    /* Scrollbar customization */
    ::-webkit-scrollbar {
        width: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: #ff6666;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)
# ----------------------------------------------------------
# PAGE CONTENT
# ----------------------------------------------------------
st.title("😴 SLEEP DURATION PREDICTION SYSTEM")
st.markdown("### Predict how long a person is likely to sleep based on health and lifestyle data")

# ----------------------------------------------------------
# LOAD AND PREPARE DATA
# ----------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("Sleep_Health.csv")
    data['BMI Category'] = data['BMI Category'].map({
        'Normal': 0,
        'Normal Weight': 1,
        'Overweight': 2,
        'Obese': 3
    })
    data['Gender'] = data['Gender'].map({'Female': 0, 'Male': 1})
    return data

data = load_data()

# Features and target variable
X = data[['Gender', 'Age', 'Quality of Sleep', 'Physical Activity Level',
          'Stress Level', 'BMI Category', 'Systolic BP', 'Diastolic BP',
          'Heart Rate', 'Daily Steps']]
y = data['Sleep Duration']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ----------------------------------------------------------
# SIDEBAR - USER INPUTS
# ----------------------------------------------------------
st.sidebar.header("Enter Patient Health Details")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
gender_val = 0 if gender == "Female" else 1

age = st.sidebar.slider("Age", 10, 100, 30)
quality = st.sidebar.slider("Quality of Sleep (1-10)", 1, 10, 7)
physical_activity = st.sidebar.slider("Physical Activity Level (1-30)", 1, 30, 15)
stress = st.sidebar.slider("Stress Level (1-10)", 1, 10, 5)
bmi_category = st.sidebar.selectbox("BMI Category", ["Normal", "Normal Weight", "Overweight", "Obese"])
bmi_val = {"Normal": 0, "Normal Weight": 1, "Overweight": 2, "Obese": 3}[bmi_category]
systolic = st.sidebar.number_input("Systolic BP (mmHg)", 90, 180, 120)
diastolic = st.sidebar.number_input("Diastolic BP (mmHg)", 60, 120, 80)
heart_rate = st.sidebar.number_input("Heart Rate (bpm)", 50, 120, 75)
daily_steps = st.sidebar.number_input("Daily Steps", 1000, 25000, 8000, step=500)

# ----------------------------------------------------------
# PREDICTION
# ----------------------------------------------------------
if st.sidebar.button("Predict Sleep Duration"):
    input_data = np.array([[gender_val, age, quality, physical_activity, stress,
                            bmi_val, systolic, diastolic, heart_rate, daily_steps]])
    predicted_sleep = model.predict(input_data)[0]

    st.markdown(f"## 💤 Predicted Sleep Duration: **{predicted_sleep:.2f} hours**")
    st.info("Based on the entered health parameters, this is the estimated average sleep duration per night.")

# ----------------------------------------------------------
# MODEL PERFORMANCE
# ----------------------------------------------------------
st.markdown("---")
st.subheader("📊 Model Performance Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("MAE", f"{mae:.3f}")
col2.metric("MSE", f"{mse:.3f}")
col3.metric("RMSE", f"{rmse:.3f}")
col4.metric("R² Score", f"{r2:.3f}")

# ----------------------------------------------------------
# MINI INTERACTIVE DASHBOARD - Sleep Health by Occupation
# ----------------------------------------------------------
st.markdown("---")
st.subheader("🧭 Sleep Health Insights by Occupation")

occupation_list = sorted(data["Occupation"].dropna().unique())
selected_occupation = st.selectbox("Select Occupation", occupation_list)
occupation_data = data[data["Occupation"] == selected_occupation]

if not occupation_data.empty:
    avg_sleep = occupation_data["Sleep Duration"].mean()
    avg_quality = occupation_data["Quality of Sleep"].mean()
    avg_stress = occupation_data["Stress Level"].mean()
    avg_steps = occupation_data["Daily Steps"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🕒 Avg Sleep Duration (hrs)", f"{avg_sleep:.2f}")
    col2.metric("💤 Avg Sleep Quality", f"{avg_quality:.1f}/10")
    col3.metric("😰 Avg Stress Level", f"{avg_stress:.1f}/10")
    col4.metric("🚶 Avg Daily Steps", f"{avg_steps:,.0f}")

    st.markdown("### 📊 Sleep Health Distribution")

    colA, colB = st.columns(2)
    with colA:
        st.write("**Sleep Duration by Age Group**")
        fig_age, ax_age = plt.subplots(figsize=(4, 3))
        age_bins = pd.cut(occupation_data["Age"], bins=[0, 25, 35, 45, 55, 65, 100])
        avg_sleep_age = occupation_data.groupby(age_bins)["Sleep Duration"].mean()
        avg_sleep_age.plot(kind="bar", color="teal", ax=ax_age)
        ax_age.set_xlabel("Age Group")
        ax_age.set_ylabel("Avg Sleep Duration (hrs)")
        st.pyplot(fig_age)

    with colB:
        st.write("**Stress vs Sleep Quality**")
        fig_scatter, ax_scatter = plt.subplots(figsize=(4, 3))
        sns.scatterplot(
            x="Stress Level",
            y="Quality of Sleep",
            data=occupation_data,
            ax=ax_scatter,
            color="royalblue"
        )
        ax_scatter.set_title("Stress Level vs Sleep Quality")
        st.pyplot(fig_scatter)

    with st.expander(f"📋 View Full {selected_occupation} Data"):
        st.dataframe(occupation_data.reset_index(drop=True)[[
            "Gender", "Age", "Sleep Duration", "Quality of Sleep",
            "Stress Level", "Physical Activity Level", "Daily Steps",
            "BMI Category", "Systolic BP", "Diastolic BP", "Heart Rate"
        ]])
else:
    st.warning("No data found for the selected occupation.")

# ----------------------------------------------------------
# DATA PREVIEW
# ----------------------------------------------------------
with st.expander("🧾 View Sample Dataset"):
    st.dataframe(data.head())
