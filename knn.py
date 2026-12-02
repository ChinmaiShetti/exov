
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# LOAD IRIS DATASET
iris = load_iris()
X = iris.data
y = iris.target


# SPLIT DATA INTO TRAINING AND TESTING
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# EUCLIDEAN DISTANCE
def euclidean_distance(point1, point2):

    difference = point1 - point2
    squared = difference ** 2
    total = np.sum(squared)
    distance = np.sqrt(total)

    return distance


# KNN PREDICTION
def knn_predict(X_train, y_train, test_point, k):

    distances = []

    # CALCULATE DISTANCE FROM TEST POINT TO EVERY TRAINING POINT
    for i in range(len(X_train)):

        dist = euclidean_distance(test_point, X_train[i])

        distances.append((dist, y_train[i]))

    # SORT DISTANCES IN ASCENDING ORDER
    distances.sort()

    # SELECT THE K NEAREST NEIGHBOURS
    k_neighbors = distances[:k]

    # COUNT VOTES FOR EACH CLASS
    class_votes = {}

    for neighbor in k_neighbors:

        label = neighbor[1]

        if label in class_votes:
            class_votes[label] = class_votes[label] + 1
        else:
            class_votes[label] = 1

    # FIND THE CLASS WITH THE MOST VOTES
    best_class = max(class_votes, key=class_votes.get)

    return best_class


# TEST THE MODEL
k = 3
y_pred = []

for test_point in X_test:

    prediction = knn_predict(X_train, y_train, test_point, k)
    y_pred.append(prediction)


# CALCULATE ACCURACY
correct = 0

for i in range(len(y_test)):
    if y_pred[i] == y_test[i]:
        correct = correct + 1

accuracy = correct / len(y_test)

print("KNN Accuracy:", accuracy)
