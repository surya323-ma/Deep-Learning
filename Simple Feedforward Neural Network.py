Write a program to Build a Simple Feedforward Neural Network?
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
# 1. Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# Normalize data (convert values from 0-255 to 0-1)
x_train = x_train / 255.0
x_test = x_test / 255.0
# 2. Build the Feedforward Neural Network
model = Sequential([
Flatten(input_shape=(28, 28)),
Dense(128, activation='relu'),
Dense(64, activation='relu'),
Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
loss='sparse_categorical_crossentropy',
metrics=['accuracy'])
# 4. Train the model
model.fit(x_train, y_train, epochs=5, batch_size=32)
# 5. Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")
# 6. Make predictions (optional)
predictions = model.predict(x_test[:5])
print("Predicted labels:", predictions.argmax(axis=1))
print("Actual labels:", y_test[:5])

output
Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
11490434/11490434 ━━━━━━━━━━━━━━━━━━━━ 0s 0us/step
/usr/local/lib/python3.12/dist-packages/keras/src/layers/reshaping/flatten.py:37: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
  super().__init__(**kwargs)
Epoch 1/5
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 9s 4ms/step - accuracy: 0.8755 - loss: 0.4227
Epoch 2/5
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 6s 3ms/step - accuracy: 0.9685 - loss: 0.1061
Epoch 3/5
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 10s 4ms/step - accuracy: 0.9789 - loss: 0.0693
Epoch 4/5
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 12s 4ms/step - accuracy: 0.9846 - loss: 0.0510
Epoch 5/5
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 10s 5ms/step - accuracy: 0.9871 - loss: 0.0404
313/313 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - accuracy: 0.9726 - loss: 0.0906
Test Accuracy: 97.66%
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 72ms/step
Predicted labels: [7 2 1 0 4]
Actual labels: [7 2 1 0 4]
