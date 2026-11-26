# Implementation of Simple Linear Regression

from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([20, 30, 40, 50, 60])

model = LinearRegression()
model.fit(X, y)

pred = model.predict([[6]])

print("Predicted Marks:", pred[0])
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
