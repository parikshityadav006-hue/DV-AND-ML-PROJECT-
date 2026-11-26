# Implementation of Multiple Linear Regression

from sklearn.linear_model import LinearRegression
import numpy as np

# Area, bedrooms, age
X = np.array([
    [1000, 2, 5],
    [1500, 3, 4],
    [2000, 3, 3],
    [2500, 4, 2],
    [3000, 4, 1]
])

y = np.array([30, 45, 60, 75, 90])

model = LinearRegression()
model.fit(X, y)

pred = model.predict([[1800, 3, 2]])

print("Predicted House Price:", pred[0])
