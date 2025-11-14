import numpy as np
from .baseLayer import BaseLayer

class Dense(BaseLayer):
    
    def __init__(self, inputSize, outputSize):
        super().__init__()

        self.weights = np.random.randn(inputSize, outputSize) * 0.01
        self.bias = np.zeros((1, outputSize))
        
    def forward(self, inputData):

        self.input = inputData
        
        # Compute output: Y = XW + B
        return np.dot(self.input, self.weights) + self.bias 

    def backward(self, outputGradient, learningRate):
        # Calculate gradient of input (to pass back to the previous layer)
        # dE/dX = dE/dY * W^T
        dInput = np.dot(outputGradient, self.weights.T)

        # Calculate gradient of weights
        # dE/dW = X^T * dE/dY
        dWeights = np.dot(self.input.T, outputGradient)
        
        # Calculate gradient of bias
        # dE/dB = sum(dE/dY)
        dBias = np.sum(outputGradient, axis=0, keepdims=True)
        
        # Update weights and bias using gradient descent
        self.weights -= learningRate * dWeights
        self.bias -= learningRate * dBias
        
        return dInput