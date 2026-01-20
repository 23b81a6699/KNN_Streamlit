import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config("KNN Classification", layout="wide")
st.title("🔢 KNN Classification using Synthetic Dataset")

# --------------------------------------------------
# Sidebar : Model Settings
# --------------------------------------------------
st.sidebar.header("KNN Settings")

n_samples = st.sidebar.slider("Number of Samples", 100, 2000, 1000)
k = st.sidebar.slider("Number of Neighbors (k)", 1, 15, 5)
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
random_state = st.sidebar.number_input("Random State", value=42)

# --------------------------------------------------
# Step 1 : Create Dataset (from notebook)
# --------------------------------------------------
st.header("Step 1 : Create Dataset")

X, y = make_classification(
    n_samples=n_samples,
    n_features=3,
    n_redundant=1,
    n_classes=2,
    random_state=random_state
)

df = pd.DataFrame(X, columns=["Feature 1", "Feature 2", "Feature 3"])
df["Target"] = y

st.success("Synthetic Dataset Created Successfully")
st.dataframe(df.head())

# --------------------------------------------------
# Step 2 : Train-Test Split
# --------------------------------------------------
st.header("Step 2 : Train-Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state
)

st.write("Training Shape :", X_train.shape)
st.write("Testing Shape :", X_test.shape)

# --------------------------------------------------
# Step 3 : Train KNN Model
# --------------------------------------------------
st.header("Step 3 : Train KNN Model")

model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

st.success("KNN Model Trained Successfully")

# --------------------------------------------------
# Step 4 : Model Evaluation
# --------------------------------------------------
st.header("Step 4 : Model Evaluation")

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
st.subheader("Accuracy Score")
st.success(f"Accuracy : {acc:.2f}")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
st.text(cm)

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# --------------------------------------------------
# Step 5 : Predict New Input
# --------------------------------------------------
st.header("Step 5 : Predict New Data Point")

col1, col2, col3 = st.columns(3)

with col1:
    f1 = st.number_input("Feature 1", value=0.0)
with col2:
    f2 = st.number_input("Feature 2", value=0.0)
with col3:
    f3 = st.number_input("Feature 3", value=0.0)

input_data = np.array([[f1, f2, f3]])

if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"Predicted Class : **{prediction[0]}**")
