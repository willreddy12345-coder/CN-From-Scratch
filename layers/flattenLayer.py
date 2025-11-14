# layers/flatten.py
import numpy as np
from .baseLayer import BaseLayer

class Flatten(BaseLayer):

    def __init__(self):
        super().__init__()

    def forward(self, inputData):
        # Cache the original shape for the backward pass
        self.originalShape = inputData.shape
        
        batchSize = self.originalShape[0]
        # Reshape to (batch_size, all_other_dimensions_multiplied)
        return inputData.reshape(batchSize, -1)

    def backward(self, outputGradient, learningRate):
        # Reshape the gradient back to the original 4D shape
        return outputGradient.reshape(self.originalShape)