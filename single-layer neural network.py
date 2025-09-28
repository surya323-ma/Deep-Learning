Write a python program to Implement Perceptron for understanding single-layer neural network?
import numpy as np

class Perceptron:
    def __init__(self, input_size, learning_rate=0.01, epochs=100):
        self.weights = np.zeros(input_size)
        self.bias = 0
        self.learning_rate = learning_rate
        self.epochs = epochs

    def activate(self, x):
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        summation = np.dot(inputs, self.weights) + self.bias
        return self.activate(summation)

    def train(self, training_inputs, labels):
        for _ in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                self.weights += self.learning_rate * (label - prediction) * inputs
                self.bias += self.learning_rate * (label - prediction)

# Example Usage (AND gate)
training_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
labels = np.array([0, 0, 0, 1])

perceptron = Perceptron(input_size=2)
perceptron.train(training_inputs, labels)

print("AND Gate Predictions:")
print(f"0 and 0: {perceptron.predict(np.array([0, 0]))}")
print(f"0 and 1: {perceptron.predict(np.array([0, 1]))}")
print(f"1 and 0: {perceptron.predict(np.array([1, 0]))}")
print(f"1 and 1: {perceptron.predict(np.array([1, 1]))}")  

output
AND Gate Predictions:
0 and 0: 0
0 and 1: 0
1 and 0: 0
1 and 1: 1
