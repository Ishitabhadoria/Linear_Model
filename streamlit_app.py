import streamlit as st
from sklearn.linear_model import LinearRegression
import numpy as np
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

st.title("Linear Regression Model")
st.write("Predict Marks from Study Hours")

# dataset
X = np.array([[1],[2],[3],[4],[5]])     # hours
y = np.array([35,40,50,55,65])          # marks

# model training
model = LinearRegression()
model.fit(X,y)

# prediction
prediction = model.predict([[6]])

# r2 score
y_pred = model.predict(X)
score = r2_score(y,y_pred)

# display output (IMPORTANT)
st.write("Predicted Marks for 6 hours:", prediction[0])
st.write("Slope:", model.coef_[0])
st.write("Intercept:", model.intercept_)
st.write("R2 Score:", score)
# 🔹 Graph
fig, ax = plt.subplots()

# scatter plot (actual data)
ax.scatter(X, y, color="blue", label="Actual Data")

# regression line
ax.plot(X, y_pred, color="red", label="Regression Line")

ax.set_xlabel("Hours Studied")
ax.set_ylabel("Marks")
ax.set_title("Hours vs Marks Prediction")
#ax.legend()

st.pyplot(fig)