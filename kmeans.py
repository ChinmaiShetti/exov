
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


# LOAD IRIS DATASET
iris = load_iris()
X = iris.data


# K-MEANS ALGORITHM
def kmeans(X, k):

    # STEP 1: RANDOMLY SELECT K CENTROIDS
    random_indices = np.random.choice(len(X), k, replace=False)
    centroids = X[random_indices]

    # REPEAT THE PROCESS 100 TIMES
    for iteration in range(100):

        labels = []

        # STEP 2: FIND THE NEAREST CENTROID FOR EACH POINT
        for x in X:

            distances = []

            for centroid in centroids:
                distance = np.linalg.norm(x - centroid)
                distances.append(distance)

            nearest_cluster = np.argmin(distances)
            labels.append(nearest_cluster)

        labels = np.array(labels)

        # STEP 3: UPDATE THE CENTROIDS
        new_centroids = []

        for i in range(k):

            cluster_points = X[labels == i]

            mean = np.mean(cluster_points, axis=0)
            new_centroids.append(mean)

        centroids = np.array(new_centroids)

    return centroids, labels


# APPLY K-MEANS
k = 3
centroids, labels = kmeans(X, k)


# PLOT THE CLUSTERS
colors = ['r', 'g', 'b']

for i in range(k):

    cluster_points = X[labels == i]

    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        c=colors[i],
        label='Cluster ' + str(i + 1)
    )


# PLOT CENTROIDS
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker='x',
    c='black',
    label='Centroids'
)

plt.title('K-Means Clustering on Iris Dataset')
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.legend()
plt.show()
