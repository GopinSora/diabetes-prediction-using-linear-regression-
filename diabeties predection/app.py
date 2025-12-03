import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


st.title("📊 Diabetes Prediction using Linear Regression")
st.write("This app uses the built-in Diabetes dataset and predicts disease progression using BMI.")

data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_simple = X[["bmi"]]

st.subheader("🔎 Dataset Preview")
st.dataframe(X_simple.head())

X_train, X_test, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.success("Model trained successfully!")

st.write("### 📈 Model Details")
st.write("**Intercept:**", model.intercept_)
st.write("**Slope (BMI coefficient):**", model.coef_[0])

st.write("### 📊 Regression Plot")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_test, y_test, label="Actual")
ax.plot(X_test, y_pred, color="red", label="Predicted Line")
ax.set_xlabel("BMI")
ax.set_ylabel("Disease Progression")
ax.set_title("Linear Regression – Diabetes Dataset")
ax.legend()

st.pyplot(fig)

st.subheader("🔮 Predict Disease Progression from BMI")

bmi_value = st.number_input("Enter BMI value:", step=0.01)

if st.button("Predict"):
    pred = model.predict([[bmi_value]])
    st.success(f"Predicted Disease Progression: **{pred[0]:.2f}**")
