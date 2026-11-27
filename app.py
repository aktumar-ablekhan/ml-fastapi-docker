import streamlit as st
import requests

API_URL = "http://localhost:8000/predict"

st.title("Iris Flower Prediction")

sepal_length = st.number_input("Sepal length", value=5.1)
sepal_width = st.number_input("Sepal width", value=3.5)
petal_length = st.number_input("Petal length", value=1.4)
petal_width = st.number_input("Petal width", value=0.2)

if st.button("Predict"):
    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        response = requests.post(API_URL, json=data)
        st.success("Prediction: " + response.json()["prediction"])
    except Exception:
        st.error("Could not connect to the API. Is it running?")
