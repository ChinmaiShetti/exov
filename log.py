from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logistic_regression(X, y):
    X = np.column_stack((np.ones(len(X)), X))
    weights = np.zeros(X.shape[1])

    for i in range(200):
        z = np.dot(X, weights)
        h = sigmoid(z)
        gradient = np.dot(X.T, h - y) / len(y)
        weights = weights - 0.001 * gradient

    return weights


def predict(data, weights, sc):
    data = sc.transform(data)
    data = np.column_stack((np.ones(len(data)), data))

    z = np.dot(data, weights)
    h = sigmoid(z)

    if h[0] > 0.5:
        return "Versicolor"
    else:
        return "Setosa"


# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Select only Setosa and Versicolor
X = X[y < 2]
y = y[y < 2]

# Standardize dataset
sc = StandardScaler()
X = sc.fit_transform(X)

# Train model
weights = logistic_regression(X, y)

# Take user input
a = float(input("Enter sepal length: "))
b = float(input("Enter sepal width: "))
c = float(input("Enter petal length: "))
d = float(input("Enter petal width: "))

user_input = np.array([[a, b, c, d]])

# Predict and display result
result = predict(user_input, weights, sc)
print("Prediction:", result)