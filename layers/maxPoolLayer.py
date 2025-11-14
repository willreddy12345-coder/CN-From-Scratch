# layers/max_pool.py
import numpy as np
from .baseLayer import BaseLayer

class MaxPool2D(BaseLayer):
    """
    A 2D Max Pooling layer.
    (N, C, H, W) format.
    """
    def __init__(self, poolSize=2, stride=2):
        super().__init__()
        self.poolSize = poolSize
        self.stride = stride

    def forward(self, inputData):
        # Input shape: (N, C, H, W)
        self.input = inputData
        
        N, C, hIn, wIn = inputData.shape
        
        # Calculate output dimensions
        hOut = (hIn - self.poolSize) // self.stride + 1
        wOut = (wIn - self.poolSize) // self.stride + 1
        
        # Initialize output
        self.output = np.zeros((N, C, hOut, wOut))
        
        # Cache the mask
        self.cacheMask = np.zeros(self.input.shape, dtype=bool)

        for b in range(N):
            for c in range(C):
                for y in range(hOut):
                    for x in range(wOut):
                        # Find the top-left corner of the patch
                        hStart = y * self.stride
                        hEnd = hStart + self.poolSize
                        wStart = x * self.stride
                        wEnd = wStart + self.poolSize
                        
                        patch = self.input[b, c, hStart:hEnd, wStart:wEnd]
                        
                        maxVal = np.max(patch)
                        self.output[b, c, y, x] = maxVal
                        
                        # Create a mask to store the location of the max value
                        mask = (patch == maxVal)
                        self.cacheMask[b, c, hStart:hEnd, wStart:wEnd] = mask
                        
        return self.output

    def backward(self, outputGradient, learningRate):
        dInput = np.zeros(self.input.shape)
        
        N, C, hOut, wOut = outputGradient.shape

        for b in range(N):
            for c in range(C):
                for y in range(hOut):
                    for x in range(wOut):
                        gradScalar = outputGradient[b, c, y, x]
                        
                        # Find the top-left corner
                        hStart = y * self.stride
                        hEnd = hStart + self.poolSize
                        wStart = x * self.stride
                        wEnd = wStart + self.poolSize
                        
                        # Get the 2D mask for this patch
                        maskPatch = self.cacheMask[b, c, hStart:hEnd, wStart:wEnd]
                        
                        # Use NumPy boolean indexing to "scatter" the gradient
                        dInputPatch = dInput[b, c, hStart:hEnd, wStart:wEnd]
                        dInputPatch[maskPatch] = gradScalar
                        
        return dInput