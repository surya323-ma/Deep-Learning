WAP in Python for feature map visualization of CNN
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

# 1. Load and preprocess MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# 2. Build a simple CNN
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# 3. Compile and train briefly (optional)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=1, batch_size=64)  # Train for 1 epoch just to initialize weights

# 4. Visualize CNN feature maps
# Select an image
image = x_test[0].reshape(1, 28, 28, 1)

# Create a new sub-model that outputs intermediate layers
layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name]
# Use model.layers[0].input to ensure the input is correctly linked
activation_model = Model(inputs=model.layers[0].input, outputs=layer_outputs)

# Get feature maps
activations = activation_model.predict(image)

# Plot feature maps of first Conv layer
first_layer_activation = activations[0]
num_filters = first_layer_activation.shape[-1]
plt.figure(figsize=(12, 8))
for i in range(min(num_filters, 16)):  # Show up to 16 filters
    plt.subplot(4, 4, i + 1)
    plt.imshow(first_layer_activation[0, :, :, i], cmap='magma')
    plt.axis('off')
plt.suptitle("Feature Maps of First Conv Layer")
plt.show()


output
/usr/local/lib/python3.12/dist-packages/keras/src/layers/convolutional/base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
  super().__init__(activity_regularizer=activity_regularizer, **kwargs)
938/938 ━━━━━━━━━━━━━━━━━━━━ 50s 52ms/step - accuracy: 0.8819 - loss: 0.3946
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 117ms/step


