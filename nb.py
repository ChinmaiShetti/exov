
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


class NaiveBayes:

    # TRAIN THE MODEL
    def fit(self, X, y):

        # Get unique classes
        self.classes = np.unique(y)

        self.mean = []
        self.var = []
        self.priors = []

        # Calculate mean, variance and prior for each class
        for c in self.classes:

            X_c = X[y == c]

            self.mean.append(np.mean(X_c, axis=0))
            self.var.append(np.var(X_c, axis=0))
            self.priors.append(len(X_c) / len(y))

        self.mean = np.array(self.mean)
        self.var = np.array(self.var)
        self.priors = np.array(self.priors)


    # PREDICT MULTIPLE SAMPLES
    def predict(self, X):

        predictions = []

        for x in X:
            result = self._predict(x)
            predictions.append(result)

        return np.array(predictions)


    # PREDICT ONE SAMPLE
    def _predict(self, x):

        posteriors = []

        for i in range(len(self.classes)):

            prior = self.priors[i]

            # Calculate likelihood
            likelihood = self._pdf(i, x)

            # Calculate posterior probability
            posterior = np.log(prior) + np.sum(np.log(likelihood))

            posteriors.append(posterior)

        # Find class with highest posterior score
        best_index = np.argmax(posteriors)

        return self.classes[best_index]


    # CALCULATE GAUSSIAN PROBABILITY
    def _pdf(self, class_index, x):

        mean = self.mean[class_index]
        var = self.var[class_index]

        numerator = np.exp(-((x - mean) ** 2) / (2 * var))

        denominator = np.sqrt(2 * np.pi * var)

        probability = numerator / denominator

        return probability


# MAIN PROGRAM

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Create Naive Bayes object
nb = NaiveBayes()

# Train the model
nb.fit(X_train, y_train)

# Make predictions
y_pred = nb.predict(X_test)

# Calculate accuracy
accuracy = np.mean(y_pred == y_test)

print("Accuracy:", accuracy)

# Print predicted flower names
print("Predictions:", iris.target_names[y_pred])
