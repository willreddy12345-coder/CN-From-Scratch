import numpy as np
from .baseLayer import BaseLayer

class Conv2D(BaseLayer):

    def __init__(self, inputChannels, numKernels, kernelSize):
        super().__init__()
        self.numKernels = numKernels
        self.kernelSize = kernelSize
        
        # Initialize kernels and biases
        self.kernels = np.random.randn(numKernels, kernelSize, kernelSize, inputChannels,stride=1) * 0.01
        self.biases = np.zeros((1, numKernels))

    def forward(self, inputData):
        # Cache input for backward pass
        self.input = inputData
        
        batchSize, hIn, wIn, cIn = inputData.shape
        
        # Calculate output dimensions
        hOut = hIn - self.kernelSize + 1
        wOut = wIn - self.kernelSize + 1
        
        # Initialize output tensor
        self.output = np.zeros((batchSize, hOut, wOut, self.numKernels))

        # Perform convolution 
        for b in range(batchSize):
            for k in range(self.numKernels):
                for y in range(hOut):
                    for x in range(wOut):
                        # Get the 3D patch (h, w, c) from the input
                        patch = self.input[b, y:y+self.kernelSize, x:x+self.kernelSize, :]
                        
                        # Perform dot product: (patch * kernel) and sum
                        convolution = np.sum(patch * self.kernels[k])
                        
                        self.output[b, y, x, k] = convolution + self.biases[0, k]
                        
        return self.output

    def backward(self, outputGradient, learningRate):
        # Initialize gradients for kernels, biases, and input
        dKernels = np.zeros(self.kernels.shape)
        dBiases = np.zeros(self.biases.shape)
        dInput = np.zeros(self.input.shape)
        
        batchSize, hOut, wOut, numKernels = outputGradient.shape

        for b in range(batchSize):
            for k in range(numKernels):
                for y in range(hOut):
                    for x in range(wOut):
                        # Get the scalar gradient value
                        gradScalar = outputGradient[b, y, x, k]
                        
                        # Get the corresponding input patch
                        patch = self.input[b, y:y+self.kernelSize, x:x+self.kernelSize, :]
                        
                        
                        # 1. Gradient for kernels (dE/dK = X * dE/dY)
                        dKernels[k] += patch * gradScalar
                        
                        # 2. Gradient for biases (dE/dB = dE/dY)
                        dBiases[0, k] += gradScalar
                        
                        # 3. Gradient for input (dE/dX = K * dE/dY)
                        # We add the gradient to the input region that contributed to it
                        dInput[b, y:y+self.kernelSize, x:x+self.kernelSize, :] += self.kernels[k] * gradScalar

        # We average the gradients over the batch
        self.kernels -= learningRate * dKernels / batchSize
        self.biases -= learningRate * dBiases / batchSize
        
        return dInput