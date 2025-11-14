import numpy as np
import tensorflow
import keras
from keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

from network.network import Network
from network.loss import softmax
from layers.convolutionalLayerUnoptimised import Conv2D
from layers.activationLayer import ReLU
from layers.maxPoolLayer import MaxPool2D
from layers.flattenLayer import Flatten
from layers.denseLayer import Dense

def main():
    # Load and Preprocess MNIST dataset
    print("Loading MNIST dataset...")
    (xTrain, yTrain), (xTest, yTest) = mnist.load_data()

    # Normalise pixel values from [0, 255] to [0, 1] and reshape
    xTrain = xTrain.astype('float32') / 255
    xTrain = xTrain.reshape(-1, 1, 28, 28) 
    
    xTest = xTest.astype('float32') / 255
    xTest = xTest.reshape(-1, 1, 28, 28) 

    # One-hot encode the labels 
    yTrain = to_categorical(yTrain, 10)
    yTest = to_categorical(yTest, 10)

    print("Using a subset of 1000 samples for training.")
    xTrain = xTrain[:1000]
    yTrain = yTrain[:1000]

    # 2. Build the CNN Architecture
    net = Network()
        
    # Layer 1: Convolution
    net.addLayer(Conv2D(inputChannels=1, numKernels=5, kernelSize=3, stride=1))
    
    # Layer 2: ReLU Activation
    net.addLayer(ReLU())
    
    # Layer 3: Max Pooling
    net.addLayer(MaxPool2D(poolSize=2, stride=2))
    
    # Layer 4: Flatten
    net.addLayer(Flatten())
    
    # Layer 5: Dense (Fully-Connected)
    net.addLayer(Dense(5 * 13 * 13, 10))
    
    #Train the Network
    net.train(
        xTrain=xTrain,
        yTrain=yTrain,
        epochs=10,
        learningRate=0.01
    )

    # Test the Network on the first 100 test samples
    print("\nTesting network...")
    correct = 0
    for x, y in zip(xTest[:100], yTest[:100]):

        sample = np.expand_dims(x, axis=0) 
        
        logits = net.predict(sample)
        
        probabilities = softmax(logits)
        
        prediction = np.argmax(probabilities)
        trueLabel = np.argmax(y)
        
        if prediction == trueLabel:
            correct += 1

    print(f"Accuracy on 100 test samples: {correct} %")

if __name__ == "__main__":
    main()