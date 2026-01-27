import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Credit Risk Prediction", layout="centered")

st.title("🏦 Credit Risk Prediction App")
st.write("Predict whether a loan will be approved or rejected")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("credit_risk.csv")

# -----------------------------
# Data Cleaning
# -----------------------------
df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())

# -----------------------------
# Encoding categorical columns
# -----------------------------
le = LabelEncoder()
df['cb_person_default_on_file'] = le.fit_transform(df['cb_person_default_on_file'])
df['person_home_ownership'] = le.fit_transform(df['person_home_ownership'])
df['loan_intent'] = le.fit_transform(df['loan_intent'])
df['loan_grade'] = le.fit_transform(df['loan_grade'])

# -----------------------------
# Split features & target
# -----------------------------
X = df.drop('loan_status', axis=1)
y = df['loan_status']

# -----------------------------
# Scaling
# -----------------------------
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# -----------------------------
# Train-test split
# -----------------------------
x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train KNN model
# -----------------------------
k = st.slider("Select K value", 1, 20, 5)
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(x_train, y_train)

# -----------------------------
# Model evaluation
# -----------------------------
y_pred = knn.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Model Performance")
st.write(f"Accuracy: **{accuracy:.2f}**")

cm = confusion_matrix(y_test, y_pred)
st.write("Confusion Matrix")
st.dataframe(cm)

# -----------------------------
# Accuracy vs K graph
# -----------------------------
accuracy_list = []
for i in range(1, 21):
    model = KNeighborsClassifier(n_neighbors=i)
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))
    accuracy_list.append(acc)

fig, ax = plt.subplots()
ax.plot(range(1, 21), accuracy_list)
ax.set_xlabel("K Value")
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy vs K")
st.pyplot(fig)

# -----------------------------
# USER INPUT SECTION
# -----------------------------
st.subheader("🔍 Predict Loan Status")

person_age = st.number_input("Age", 18, 100, 30)
person_income = st.number_input("Annual Income", 0, 1000000, 80000)

home_map = {
    "RENT": 0,
    "MORTGAGE": 1,
    "OWN": 2,
    "OTHER": 3
}
person_home_ownership = home_map[
    st.selectbox("Home Ownership", home_map.keys())
]

person_emp_length = st.number_input("Employment Length (years)", 0.0, 50.0, 5.0)

intent_map = {
    "EDUCATION": 0,
    "MEDICAL": 1,
    "PERSONAL": 2,
    "VENTURE": 3,
    "HOME IMPROVEMENT": 4,
    "DEBT CONSOLIDATION": 5
}
loan_intent = intent_map[
    st.selectbox("Loan Intent", intent_map.keys())
]

grade_map = {
    "A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6
}
loan_grade = grade_map[
    st.selectbox("Loan Grade", grade_map.keys())
]

loan_amnt = st.number_input("Loan Amount", 500, 50000, 10000)
loan_int_rate = st.number_input("Interest Rate (%)", 1.0, 40.0, 9.5)
loan_percent_income = st.number_input("Loan % of Income", 0.0, 1.0, 0.2)

cb_default = st.selectbox("Previous Default", ["No", "Yes"])
cb_default = 1 if cb_default == "Yes" else 0

cred_hist = st.number_input("Credit History Length (years)", 0, 50, 5)

# -----------------------------
# Input array (ORDER MUST MATCH TRAINING)
# -----------------------------
input_data = np.array([[
    person_age,
    person_income,
    person_home_ownership,
    person_emp_length,
    loan_intent,
    loan_grade,
    loan_amnt,
    loan_int_rate,
    loan_percent_income,
    cb_default,
    cred_hist
]])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Loan Status"):
    input_scaled = sc.transform(input_data)
    prediction = knn.predict(input_scaled)

    if prediction[0] == 1:
        st.error("❌ Loan Rejected")
    else:
        st.success("✅ Loan Approved")
