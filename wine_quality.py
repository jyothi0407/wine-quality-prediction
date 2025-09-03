import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Title
st.title("🍷 Wine Quality Prediction App")
st.write("Predict wine quality (Red or White) based on physicochemical properties.")

# Dataset selection
wine_type = st.radio("Select Wine Type", ["Red Wine", "White Wine"])

@st.cache_data
def load_data(wine_type):
    if wine_type == "Red Wine":
        return pd.read_csv("winequality-red.csv")   # Ensure file is in same folder
    else:
        return pd.read_csv("winequality-white.csv") # Ensure file is in same folder

df = load_data(wine_type)

# Show dataset preview
if st.checkbox("Show Dataset"):
    st.dataframe(df.head())

# Features & target
X = df.drop("quality", axis=1)
y = df["quality"]

# Split dataset
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
@st.cache_resource
def train_model(xtrain, ytrain):
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(xtrain, ytrain)
    return model

model = train_model(xtrain, ytrain)

# Sidebar for user input
st.sidebar.header(f"Input Properties ({wine_type})")

def user_input():
    data = {}
    for col in X.columns:
        data[col] = st.sidebar.slider(col, float(X[col].min()), float(X[col].max()), float(X[col].mean()))
    features = pd.DataFrame([data])
    return features

input_data = user_input()

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.subheader(f"Predicted {wine_type} Quality 🍷")
    st.write(f"Quality Score: **{prediction}**")

    if prediction <= 4:
        st.error("❌ Poor Quality Wine")
    elif prediction <= 6:
        st.warning("⚠️ Average Quality Wine")
    else:
        st.success("✅ Good Quality Wine")

# Model Accuracy
if st.checkbox("Show Model Accuracy"):
    ypred = model.predict(xtest)
    acc = accuracy_score(ytest, ypred)
    st.write(f"Model Accuracy: **{acc*100:.2f}%**")
