# Modified from Stephen Marsland's perceptron example
# Adds both batch and sequential update training methods.
# Python 3 compatible.

import numpy as np


class pcn:
    """A basic Perceptron."""

    def __init__(self, inputs, targets):
        """Constructor."""
        if np.ndim(inputs) > 1:
            self.nIn = np.shape(inputs)[1]
        else:
            self.nIn = 1

        if np.ndim(targets) > 1:
            self.nOut = np.shape(targets)[1]
        else:
            self.nOut = 1

        self.nData = np.shape(inputs)[0]

        # Initialise network
        self.weights = np.random.rand(self.nIn + 1, self.nOut) * 0.1 - 0.05

    def pcntrain_batch(self, inputs, targets, eta, nIterations):
        """
        Batch perceptron training.

        All training examples are evaluated first.
        Then one weight update is made using the total error.
        """
        inputs = np.concatenate((inputs, -np.ones((self.nData, 1))), axis=1)

        for _ in range(nIterations):
            activations = self.pcnfwd(inputs)
            self.weights -= eta * np.dot(np.transpose(inputs), activations - targets)

    def pcntrain_sequential(self, inputs, targets, eta, nIterations, shuffle=False):
        """
        Sequential / online perceptron training.

        Each training example is evaluated and the weights are updated immediately
        before moving to the next training example.
        """
        inputs = np.concatenate((inputs, -np.ones((self.nData, 1))), axis=1)
        order = np.arange(self.nData)

        for _ in range(nIterations):
            if shuffle:
                np.random.shuffle(order)

            for i in order:
                x_i = inputs[i:i + 1, :]       # shape: (1, nIn + 1)
                t_i = targets[i:i + 1, :]      # shape: (1, nOut)

                activation = self.pcnfwd(x_i)
                self.weights -= eta * np.dot(np.transpose(x_i), activation - t_i)

    def pcnfwd(self, inputs):
        """Run the network forward."""
        activations = np.dot(inputs, self.weights)
        return np.where(activations > 0, 1, 0)

    def predict(self, inputs):
        """Predict outputs for raw inputs without bias column."""
        inputs = np.concatenate((inputs, -np.ones((np.shape(inputs)[0], 1))), axis=1)
        return self.pcnfwd(inputs)

    def accuracy(self, inputs, targets):
        """Return accuracy for binary classification."""
        outputs = self.predict(inputs)
        return np.mean(outputs == targets)

    def confmat(self, inputs, targets):
        """Print confusion matrix and accuracy."""
        inputs = np.concatenate((inputs, -np.ones((self.nData, 1))), axis=1)

        outputs = np.dot(inputs, self.weights)

        nClasses = np.shape(targets)[1]

        if nClasses == 1:
            nClasses = 2
            outputs = np.where(outputs > 0, 1, 0)
        else:
            outputs = np.argmax(outputs, 1)
            targets = np.argmax(targets, 1)

        cm = np.zeros((nClasses, nClasses))
        for i in range(nClasses):
            for j in range(nClasses):
                cm[i, j] = np.sum(np.where(outputs == i, 1, 0) *
                                  np.where(targets == j, 1, 0))

        print(cm)
        print(np.trace(cm) / np.sum(cm))


def compare_logic(seed=1, eta=0.25, nIterations=10):
    """
    Compare batch and sequential updates on AND and XOR.

    AND is linearly separable, so perceptron should learn it.
    XOR is not linearly separable, so perceptron cannot fully learn it.
    """
    np.random.seed(seed)

    datasets = {
        "AND": np.array([[0, 0, 0],
                         [0, 1, 0],
                         [1, 0, 0],
                         [1, 1, 1]]),
        "XOR": np.array([[0, 0, 0],
                         [0, 1, 1],
                         [1, 0, 1],
                         [1, 1, 0]])
    }

    for name, data in datasets.items():
        inputs = data[:, 0:2]
        targets = data[:, 2:]

        # Use the same initial weights for a fair comparison.
        batch_model = pcn(inputs, targets)
        initial_weights = batch_model.weights.copy()

        sequential_model = pcn(inputs, targets)
        sequential_model.weights = initial_weights.copy()

        batch_model.pcntrain_batch(inputs, targets, eta, nIterations)
        sequential_model.pcntrain_sequential(inputs, targets, eta, nIterations)

        print(f"\n{name}")
        print("Initial weights:")
        print(initial_weights)

        print("Batch final weights:")
        print(batch_model.weights)
        print("Batch predictions:")
        print(batch_model.predict(inputs).T)
        print("Batch accuracy:", batch_model.accuracy(inputs, targets))

        print("Sequential final weights:")
        print(sequential_model.weights)
        print("Sequential predictions:")
        print(sequential_model.predict(inputs).T)
        print("Sequential accuracy:", sequential_model.accuracy(inputs, targets))


if __name__ == "__main__":
    compare_logic()
