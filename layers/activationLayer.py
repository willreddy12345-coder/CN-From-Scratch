import numpy as np
from .baseLayer import BaseLayer

class ReLU(BaseLayer):

    def __init__(self):
        super().__init__()
        
    def forward(self, inputData):

        self.input = inputData
        return np.maximum(0, self.input)

    def backward(self, outputGradient, learningRate):
        mask = (self.input > 0) * 1
        return outputGradient * mask
