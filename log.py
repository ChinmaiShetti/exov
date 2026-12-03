import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

iris = load_iris()

X = np.array(iris.data[:, 2])
Y = np.array(iris.target)

mask = (Y == 0) | (Y == 1)
X = X[mask]
Y = Y[mask]

w = 0.1
b = 0.1
alpha = 0.01

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

for i in range(1000):

    for j in range(len(X)):
        x = X[j]
        y = Y[j]

        z = w * x + b
        a = sigmoid(z)

        dw = x * (a - y)
        db = a - y

        w = w - alpha * dw
        b = b - alpha * db

# PREDICTION
val = float(input("Enter Petal Length: "))

neva = sigmoid(w * val + b)

if neva >= 0.5:
    print("Versicolor")
else:
    print("Setosa")

# PLOTTING
plt.scatter(X, Y, c=Y)

x_curve = np.linspace(min(X), max(X), 100)
y_curve = sigmoid(w * x_curve + b)

plt.plot(x_curve, y_curve)
plt.xlabel("Petal Length")
plt.ylabel("Probability")
plt.show()